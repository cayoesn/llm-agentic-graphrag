"""Neo4j Community async GraphRAG store and NetworkX InMemoryGraphStore for hermetic tests."""

from collections import defaultdict
from typing import Any, Protocol

import networkx as nx
from neo4j import AsyncDriver, AsyncGraphDatabase

from app.graph.models import Community, Entity, GraphSubgraphResult, Relation
from app.ingestion.models import DocumentChunk


class GraphStore(Protocol):
    """Protocol shared by Neo4jGraphStore and InMemoryGraphStore."""

    async def ensure_constraints(self) -> None:
        ...

    async def upsert_chunk_graph(
        self,
        chunk: DocumentChunk,
        entities: list[Entity],
        relations: list[Relation],
    ) -> None:
        ...

    async def query_subgraph(
        self,
        query_terms: list[str],
        max_hops: int = 2,
        limit: int = 10,
    ) -> GraphSubgraphResult:
        ...

    async def detect_communities(self) -> list[Community]:
        ...

    async def list_entities(self, limit: int = 50) -> list[dict[str, Any]]:
        ...

    async def health_check(self) -> bool:
        ...

    async def close(self) -> None:
        ...


class Neo4jGraphStore:
    """Production async Neo4j Community store executing parameterized Cypher multi-hop queries."""

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "graphrag_secret",
        timeout_seconds: float = 8.0,
    ) -> None:
        self.uri = uri
        self.timeout_seconds = timeout_seconds
        self._driver: AsyncDriver = AsyncGraphDatabase.driver(uri, auth=(user, password))

    async def ensure_constraints(self) -> None:
        statements = [
            "CREATE CONSTRAINT entity_norm_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.normalized_name IS UNIQUE",
            "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
            "CREATE CONSTRAINT doc_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.doc_id IS UNIQUE",
        ]
        async with self._driver.session() as session:
            for stmt in statements:
                await session.run(stmt)

    async def upsert_chunk_graph(
        self,
        chunk: DocumentChunk,
        entities: list[Entity],
        relations: list[Relation],
    ) -> None:
        async with self._driver.session() as session:
            await session.run(
                """
                MERGE (d:Document {doc_id: $doc_id})
                SET d.source_file = $source_file, d.archive_path = $archive_path
                MERGE (c:Chunk {chunk_id: $chunk_id})
                SET c.page_number = $page_number, c.source_file = $source_file
                MERGE (d)-[:HAS_CHUNK]->(c)
                """,
                doc_id=chunk.doc_id,
                source_file=chunk.source_file,
                archive_path=chunk.archive_path,
                chunk_id=chunk.chunk_id,
                page_number=chunk.page_number,
            )
            if entities:
                await session.run(
                    """
                    MATCH (c:Chunk {chunk_id: $chunk_id})
                    UNWIND $entities AS ent
                    MERGE (e:Entity {normalized_name: ent.normalized_name})
                    ON CREATE SET e.name = ent.name, e.entity_type = ent.entity_type
                    MERGE (c)-[:MENTIONS]->(e)
                    """,
                    chunk_id=chunk.chunk_id,
                    entities=[e.model_dump() for e in entities],
                )
            if relations:
                await session.run(
                    """
                    UNWIND $relations AS rel
                    MATCH (s:Entity {normalized_name: rel.source})
                    MATCH (t:Entity {normalized_name: rel.target})
                    MERGE (s)-[r:RELATES_TO {relation_type: rel.relation_type}]->(t)
                    ON CREATE SET r.weight = rel.weight, r.chunk_ids = [rel.chunk_id]
                    ON MATCH SET r.weight = r.weight + rel.weight,
                                 r.chunk_ids = CASE
                                     WHEN NOT rel.chunk_id IN r.chunk_ids THEN r.chunk_ids + rel.chunk_id
                                     ELSE r.chunk_ids
                                 END
                    """,
                    relations=[r.model_dump() for r in relations],
                )

    async def query_subgraph(
        self,
        query_terms: list[str],
        max_hops: int = 2,
        limit: int = 10,
    ) -> GraphSubgraphResult:
        if not query_terms:
            return GraphSubgraphResult()

        hops = max(1, min(3, max_hops))
        async with self._driver.session() as session:
            # 1. Seed matching entities
            seed_res = await session.run(
                """
                MATCH (e:Entity)
                WHERE ANY(term IN $terms WHERE e.normalized_name CONTAINS term OR term CONTAINS e.normalized_name)
                RETURN e.normalized_name AS norm, e.name AS name
                LIMIT 12
                """,
                terms=query_terms,
            )
            seeds = [record async for record in seed_res]
            if not seeds:
                return GraphSubgraphResult()

            seed_norms = [s["norm"] for s in seeds]
            matched_names = [s["name"] for s in seeds]

            # 2. Multi-hop traversal collecting neighbor entities, paths, and supporting chunks
            path_res = await session.run(
                f"""
                MATCH (seed:Entity)
                WHERE seed.normalized_name IN $seeds
                OPTIONAL MATCH p = (seed)-[rels:RELATES_TO*1..{hops}]-(neighbor:Entity)
                WITH seed, neighbor, rels, length(p) AS hop_dist
                OPTIONAL MATCH (c:Chunk)-[:MENTIONS]->(target:Entity)
                WHERE target IN [seed, neighbor]
                RETURN seed.name AS seed_name,
                       neighbor.name AS neighbor_name,
                       [r IN rels | r.relation_type] AS rel_types,
                       hop_dist,
                       collect(DISTINCT c.chunk_id) AS chunk_ids
                LIMIT $row_limit
                """,
                seeds=seed_norms,
                row_limit=limit * 4,
            )

            chunk_scores: dict[str, float] = defaultdict(float)
            paths: list[str] = []
            max_hop_seen = 0

            async for row in path_res:
                hop_dist = int(row["hop_dist"] or 0)
                max_hop_seen = max(max_hop_seen, hop_dist)
                if row["neighbor_name"] and row["rel_types"]:
                    rel_chain = " -> ".join(row["rel_types"])
                    path_str = f"{row['seed_name']} -[{rel_chain}]-> {row['neighbor_name']}"
                    if path_str not in paths and len(paths) < 12:
                        paths.append(path_str)
                weight = 1.0 / (1.0 + hop_dist)
                for cid in row["chunk_ids"] or []:
                    chunk_scores[cid] += weight

            ranked_chunks = [
                cid for cid, _score in sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)[:limit]
            ]

            comm_res = await session.run(
                """
                MATCH (e:Entity)-[:BELONGS_TO]->(com:Community)
                WHERE e.normalized_name IN $seeds
                RETURN DISTINCT com.summary AS summary
                LIMIT 5
                """,
                seeds=seed_norms,
            )
            communities = [row["summary"] async for row in comm_res if row["summary"]]

            return GraphSubgraphResult(
                matched_entities=matched_names,
                paths=paths,
                chunk_ids=ranked_chunks,
                community_summaries=communities,
                hops_traversed=max_hop_seen,
            )

    async def detect_communities(self) -> list[Community]:
        """Compute modularity communities via NetworkX over Neo4j entity graph and persist summaries."""
        g: nx.Graph = nx.Graph()
        async with self._driver.session() as session:
            res = await session.run(
                """
                MATCH (s:Entity)-[r:RELATES_TO]->(t:Entity)
                RETURN s.normalized_name AS src, s.name AS src_name,
                       t.normalized_name AS dst, t.name AS dst_name,
                       r.weight AS weight
                """
            )
            names: dict[str, str] = {}
            async for row in res:
                names[row["src"]] = row["src_name"]
                names[row["dst"]] = row["dst_name"]
                g.add_edge(row["src"], row["dst"], weight=float(row["weight"] or 1.0))

        if g.number_of_nodes() == 0:
            return []

        raw_comms = list(nx.algorithms.community.greedy_modularity_communities(g))
        communities: list[Community] = []
        async with self._driver.session() as session:
            for idx, members in enumerate(raw_comms, start=1):
                cid = f"comm-{idx}"
                member_names = sorted(names.get(m, m) for m in members)
                summary = f"Community {cid} links {len(member_names)} entities: {', '.join(member_names[:8])}."
                communities.append(Community(community_id=cid, entities=member_names, summary=summary))
                await session.run(
                    """
                    MERGE (com:Community {community_id: $cid})
                    SET com.summary = $summary
                    WITH com
                    UNWIND $members AS norm
                    MATCH (e:Entity {normalized_name: norm})
                    MERGE (e)-[:BELONGS_TO]->(com)
                    """,
                    cid=cid,
                    summary=summary,
                    members=list(members),
                )
        return communities

    async def list_entities(self, limit: int = 50) -> list[dict[str, Any]]:
        async with self._driver.session() as session:
            res = await session.run(
                """
                MATCH (e:Entity)
                OPTIONAL MATCH (e)-[r:RELATES_TO]-(other:Entity)
                RETURN e.name AS name, e.entity_type AS entity_type, count(DISTINCT other) AS degree
                ORDER BY degree DESC, name ASC
                LIMIT $limit
                """,
                limit=limit,
            )
            return [
                {"name": row["name"], "entity_type": row["entity_type"], "degree": int(row["degree"])}
                async for row in res
            ]

    async def health_check(self) -> bool:
        try:
            await self._driver.verify_connectivity()
            return True
        except Exception:
            return False

    async def close(self) -> None:
        await self._driver.close()


class InMemoryGraphStore:
    """NetworkX-backed Knowledge Graph store implementing exact multi-hop GraphRAG for hermetic tests."""

    def __init__(self) -> None:
        self._graph: nx.Graph = nx.Graph()
        self._entity_chunks: dict[str, set[str]] = defaultdict(set)
        self._communities: dict[str, Community] = {}
        self._entity_community: dict[str, str] = {}

    async def ensure_constraints(self) -> None:
        return None

    async def upsert_chunk_graph(
        self,
        chunk: DocumentChunk,
        entities: list[Entity],
        relations: list[Relation],
    ) -> None:
        for ent in entities:
            if not self._graph.has_node(ent.normalized_name):
                self._graph.add_node(
                    ent.normalized_name,
                    name=ent.name,
                    entity_type=ent.entity_type,
                )
            self._entity_chunks[ent.normalized_name].add(chunk.chunk_id)

        for rel in relations:
            if self._graph.has_node(rel.source) and self._graph.has_node(rel.target):
                if self._graph.has_edge(rel.source, rel.target):
                    edge = self._graph[rel.source][rel.target]
                    edge["weight"] = float(edge["weight"]) + rel.weight
                    edge["relation_types"].add(rel.relation_type)
                    edge["chunk_ids"].add(rel.chunk_id)
                else:
                    self._graph.add_edge(
                        rel.source,
                        rel.target,
                        weight=rel.weight,
                        relation_types={rel.relation_type},
                        chunk_ids={rel.chunk_id},
                    )

    async def query_subgraph(
        self,
        query_terms: list[str],
        max_hops: int = 2,
        limit: int = 10,
    ) -> GraphSubgraphResult:
        if not query_terms or self._graph.number_of_nodes() == 0:
            return GraphSubgraphResult()

        seeds: list[str] = []
        for node in self._graph.nodes:
            if any(term in node or node in term for term in query_terms):
                seeds.append(node)
        if not seeds:
            return GraphSubgraphResult()

        seeds = seeds[:12]
        matched_names = [str(self._graph.nodes[n]["name"]) for n in seeds]
        chunk_scores: dict[str, float] = defaultdict(float)
        paths: list[str] = []
        max_hop_seen = 0

        for seed in seeds:
            # Score direct chunks mentioning seed
            for cid in self._entity_chunks.get(seed, set()):
                chunk_scores[cid] += 1.0

            lengths = nx.single_source_shortest_path_length(self._graph, seed, cutoff=max_hops)
            for neighbor, dist in lengths.items():
                if dist == 0:
                    continue
                max_hop_seen = max(max_hop_seen, dist)
                hop_weight = 1.0 / (1.0 + dist)
                for cid in self._entity_chunks.get(neighbor, set()):
                    chunk_scores[cid] += hop_weight

                if len(paths) < 12:
                    node_path = nx.shortest_path(self._graph, seed, neighbor)
                    segs: list[str] = []
                    for i in range(len(node_path) - 1):
                        u, v = node_path[i], node_path[i + 1]
                        rel_types = sorted(self._graph[u][v]["relation_types"])
                        segs.append(f"{self._graph.nodes[u]['name']} -[{rel_types[0]}]-> {self._graph.nodes[v]['name']}")
                    path_str = " | ".join(segs)
                    if path_str not in paths:
                        paths.append(path_str)

        ranked_chunks = [
            cid for cid, _score in sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)[:limit]
        ]

        comm_summaries: list[str] = []
        for seed in seeds:
            comm_id = self._entity_community.get(seed)
            if comm_id and comm_id in self._communities:
                summary = self._communities[comm_id].summary
                if summary not in comm_summaries:
                    comm_summaries.append(summary)

        return GraphSubgraphResult(
            matched_entities=matched_names,
            paths=paths,
            chunk_ids=ranked_chunks,
            community_summaries=comm_summaries,
            hops_traversed=max_hop_seen,
        )

    async def detect_communities(self) -> list[Community]:
        if self._graph.number_of_nodes() == 0:
            return []
        raw_comms = (
            list(nx.algorithms.community.greedy_modularity_communities(self._graph))
            if self._graph.number_of_edges() > 0
            else [set(self._graph.nodes)]
        )
        self._communities.clear()
        self._entity_community.clear()
        results: list[Community] = []
        for idx, members in enumerate(raw_comms, start=1):
            cid = f"comm-{idx}"
            names = sorted(str(self._graph.nodes[m]["name"]) for m in members)
            summary = f"Community {cid} links {len(names)} entities: {', '.join(names[:8])}."
            comm = Community(community_id=cid, entities=names, summary=summary)
            self._communities[cid] = comm
            for m in members:
                self._entity_community[m] = cid
            results.append(comm)
        return results

    async def list_entities(self, limit: int = 50) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = [
            {
                "name": str(data["name"]),
                "entity_type": str(data["entity_type"]),
                "degree": int(self._graph.degree(node)),
            }
            for node, data in self._graph.nodes(data=True)
        ]
        rows.sort(key=lambda r: (-int(r["degree"]), str(r["name"])))
        return rows[:limit]

    async def health_check(self) -> bool:
        return True

    async def close(self) -> None:
        return None
