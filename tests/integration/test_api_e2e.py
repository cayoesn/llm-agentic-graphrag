"""End-to-end hermetic integration tests across Ingestion (7 formats + ZIP + OCR), Agent Chat, Memory, Graph, SSE, and Prometheus."""

from httpx import AsyncClient

from eval.dataset_generator import generate_demo_corpus_bytes


async def test_full_api_e2e_ingestion_chat_memory_graph_and_metrics(hermetic_client: AsyncClient) -> None:
    # 1. Health endpoints
    live = await hermetic_client.get("/health/live")
    assert live.status_code == 200
    ready = await hermetic_client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"

    # 2. Upload all 7 real formats (including scanned PDF, PNG OCR, DOCX, XLSX, PPTX, and nested ZIP!)
    corpus = generate_demo_corpus_bytes()
    total_chunks = 0
    ocr_detected = 0
    for filename, payload in corpus.items():
        resp = await hermetic_client.post(
            "/v1/ingest/upload",
            files={"file": (filename, payload, "application/octet-stream")},
        )
        assert resp.status_code == 200, f"Failed uploading {filename}: {resp.text}"
        data = resp.json()
        assert data["status"] == "completed"
        assert data["chunks_created"] >= 1
        total_chunks += data["chunks_created"]
        ocr_detected += data["ocr_files_count"]

    assert total_chunks >= 9
    assert ocr_detected >= 3  # scanned PDF + incident PNG + badge PNG inside ZIP!

    # 3. Turn 1: Save user identity & preference in memory
    t1 = await hermetic_client.post(
        "/v1/chat",
        json={
            "user_id": "cayo",
            "session_id": "sess-1",
            "query": "Meu nome é Cayo Eduardo, trabalho como Staff AI Engineer e eu prefiro respostas com citações.",
        },
    )
    assert t1.status_code == 200
    d1 = t1.json()
    assert d1["route_decision"] == "memory_only"
    assert d1["telemetry_summary"]["long_term_memories_written"] >= 2

    # 4. Turn 2: Cross-document GraphRAG + Hybrid RAG question
    t2 = await hermetic_client.post(
        "/v1/chat",
        json={
            "user_id": "cayo",
            "session_id": "sess-1",
            "query": "Who owns the project hosted on AlphaCloud Kubernetes infrastructure and which committee do they report to?",
        },
    )
    assert t2.status_code == 200
    d2 = t2.json()
    assert d2["route_decision"] == "tri_modal_graphrag"
    assert d2["memory_used"] is True
    assert len(d2["citations"]) >= 1
    assert d2["faithfulness_score"] >= 0.7
    assert "graphrag" in d2["telemetry_summary"]["resources_activated"]
    assert "opensearch_bm25" in d2["telemetry_summary"]["resources_activated"]
    assert "opensearch_knn" in d2["telemetry_summary"]["resources_activated"]

    # 5. Turn 3: Query OCR text extracted from PNG inside nested ZIP!
    t3 = await hermetic_client.post(
        "/v1/chat",
        json={
            "user_id": "cayo",
            "session_id": "sess-2",
            "query": "What hardware key is required by badge policy ZT-304 for production deploy?",
        },
    )
    assert t3.status_code == 200
    d3 = t3.json()
    assert any("badge_access.png" in c["label"] for c in d3["citations"])
    assert "FIDO2" in d3["answer"].upper()

    # 6. SSE Streaming endpoint
    stream = await hermetic_client.post(
        "/v1/chat/stream",
        json={"user_id": "cayo", "session_id": "sess-2", "query": "What is error code NX-4091?"},
    )
    assert stream.status_code == 200
    assert "event: route" in stream.text
    assert "event: token" in stream.text
    assert "event: done" in stream.text

    # 7. Memory inspection & Ebbinghaus consolidation
    mem_resp = await hermetic_client.get("/v1/memory/cayo?session_id=sess-1")
    assert mem_resp.status_code == 200
    mem_data = mem_resp.json()
    assert mem_data["user_profile"]["name"] == "Cayo Eduardo"
    assert len(mem_data["long_term_memories"]) >= 2

    cons_resp = await hermetic_client.post("/v1/memory/cayo/consolidate")
    assert cons_resp.status_code == 200

    # 8. Graph inspection (entities + subgraph) and job lookup
    ent_resp = await hermetic_client.get("/v1/graph/entities")
    assert ent_resp.status_code == 200
    assert ent_resp.json()["count"] >= 5

    sub_resp = await hermetic_client.get("/v1/graph/subgraph?query=AlphaCloud+Project+Helios")
    assert sub_resp.status_code == 200
    assert "AlphaCloud" in sub_resp.json()["matched_entities"]

    missing_job = await hermetic_client.get("/v1/ingest/jobs/nonexistent")
    assert missing_job.status_code == 404

    # 9. Prometheus metrics prove all subsystems were metered
    metrics = await hermetic_client.get("/metrics")
    assert metrics.status_code == 200
    text = metrics.text
    assert "agent_resource_activations_total" in text
    assert "ingestion_files_total" in text
    assert 'extension=".pdf",ocr_used="true"' in text
    assert 'extension=".zip"' in text


async def test_api_rejects_malicious_zip_and_unsupported_extension(hermetic_client: AsyncClient) -> None:
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../../etc/passwd", b"root:x:0:0")

    bad_zip = await hermetic_client.post(
        "/v1/ingest/upload",
        files={"file": ("evil.zip", buf.getvalue(), "application/zip")},
    )
    assert bad_zip.status_code == 400
    assert bad_zip.json()["detail"]["code"] == "path_traversal"

    bad_ext = await hermetic_client.post(
        "/v1/ingest/upload",
        files={"file": ("malware.exe", b"MZ\x90", "application/octet-stream")},
    )
    assert bad_ext.status_code == 415
