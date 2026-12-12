"""End-to-end live demo exercising 7-format OCR + ZIP ingestion, multi-turn memory, Tri-Modal GraphRAG, and Observability."""

import argparse
import asyncio
from pathlib import Path

import httpx

from eval.dataset_generator import write_demo_corpus


async def run_demo(base_url: str, corpus_dir: Path) -> None:
    url = base_url.rstrip("/")
    files = write_demo_corpus(corpus_dir)
    print(f"\n=== 1. Generated {len(files)} multi-format demo files in {corpus_dir} ===")

    async with httpx.AsyncClient(timeout=180.0) as client:
        ready = await client.get(f"{url}/health/ready")
        ready.raise_for_status()
        print("Health Ready:", ready.json())

        print("\n=== 2. Ingesting all 7 extensions (including scanned PDF OCR, PNG OCR & nested ZIP) ===")
        for path in files:
            with path.open("rb") as fh:
                resp = await client.post(
                    f"{url}/v1/ingest/upload",
                    files={"file": (path.name, fh.read(), "application/octet-stream")},
                )
            resp.raise_for_status()
            rep = resp.json()
            print(
                f"  - {path.name:30s} -> status={rep['status']} files={rep['files_processed']} "
                f"ocr={rep['ocr_files_count']} chunks={rep['chunks_created']} "
                f"entities={rep['entities_extracted']} relations={rep['relations_extracted']} "
                f"({rep['duration_ms']} ms)"
            )

        print("\n=== 3. Multi-Turn Agent Conversation (Short-Term + Long-Term Memory + Hybrid RAG + Neo4j GraphRAG) ===")
        turns = [
            ("sess-1", "Meu nome é Cayo Eduardo, trabalho como Staff AI Engineer e eu prefiro respostas objetivas com citações."),
            ("sess-1", "Who owns the project hosted on AlphaCloud Kubernetes infrastructure and which committee do they report to?"),
            ("sess-1", "According to directive SEC-7721 in the scanned memo, how often must encryption keys rotate?"),
            ("sess-2", "What hardware key is required by badge policy ZT-304 inside the onboarding bundle?"),
            ("sess-2", "Você lembra meu nome e como prefiro receber respostas?"),
        ]
        for idx, (sess, query) in enumerate(turns, start=1):
            chat = await client.post(
                f"{url}/v1/chat",
                json={"user_id": "cayo_demo", "session_id": sess, "query": query},
            )
            chat.raise_for_status()
            data = chat.json()
            tel = data["telemetry_summary"]
            print(f"\n--- Turn {idx} [session={sess} | route={data['route_decision']}] ---")
            print(f"Query:   {query}")
            print(f"Answer:  {data['answer']}")
            print(f"Cites:   {[c['label'] for c in data['citations'][:3]]}")
            print(f"Graph:   entities={data['graph_entities'][:5]} | hops={tel['graphrag_hops_traversed']}")
            print(
                f"Metrics: resources={tel['resources_activated']} | faithfulness={data['faithfulness_score']} "
                f"| trace_id={tel['trace_id']} | latency={tel['total_latency_ms']} ms"
            )

        print("\n=== 4. Inspecting Cognitive Memory & Ebbinghaus Consolidation ===")
        mem = await client.get(f"{url}/v1/memory/cayo_demo?session_id=sess-1")
        mem.raise_for_status()
        mdata = mem.json()
        print(f"Profile: {mdata['user_profile']}")
        print(f"Short-Term Turns: {len(mdata['short_term_turns'])} | Long-Term Items: {len(mdata['long_term_memories'])}")

        cons = await client.post(f"{url}/v1/memory/cayo_demo/consolidate")
        cons.raise_for_status()
        print("Ebbinghaus Consolidation:", cons.json())

        print("\n=== 5. Inspecting Neo4j Knowledge Graph Top Entities ===")
        ents = await client.get(f"{url}/v1/graph/entities?limit=10")
        ents.raise_for_status()
        print("Top Entities:", ents.json()["entities"][:8])

        print("\n=== 6. Verifying Prometheus Metrics Snapshot ===")
        prom = await client.get(f"{url}/metrics")
        prom.raise_for_status()
        for line in prom.text.splitlines():
            if line.startswith(("agent_resource_activations_total{", "ingestion_files_total{", "memory_operations_total{")):
                print(" ", line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live E2E demo against llm-agentic-graphrag API")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--corpus-dir", default="data/demo_corpus")
    args = parser.parse_args()
    asyncio.run(run_demo(args.base_url, Path(args.corpus_dir)))


if __name__ == "__main__":
    main()
