"""Generates a crisp, dark-mode animated architecture & data-flow GIF for GitHub README."""

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WIDTH = 1240
HEIGHT = 720
SCALE = 2  # 2x supersampling for razor-sharp anti-aliased lines, cards & arrows

BG = (11, 17, 32)
GRID_DOT = (30, 41, 59)
CARD_BG = (19, 28, 49)
CARD_ACTIVE_BG = (26, 40, 68)
CARD_BORDER = (51, 65, 85)
TEXT_PRIMARY = (241, 245, 249)
TEXT_MUTED = (148, 163, 184)
HEADER_BG = (15, 23, 42)
FOOTER_BG = (15, 23, 42)

CYAN = (56, 189, 248)
EMERALD = (52, 211, 153)
VIOLET = (167, 139, 250)
AMBER = (251, 191, 36)
INDIGO = (129, 140, 248)
ROSE = (244, 114, 182)
TEAL = (45, 212, 191)


@dataclass(frozen=True)
class NodeBox:
    id: str
    title: str
    subtitle: str
    x: int
    y: int
    w: int
    h: int
    accent: tuple[int, int, int]
    tag: str = ""

    @property
    def cx(self) -> int:
        return self.x + self.w // 2

    @property
    def cy(self) -> int:
        return self.y + self.h // 2

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size * SCALE)
    return ImageFont.load_default()


FONT_H1 = _load_font(20, bold=True)
FONT_H2 = _load_font(12, bold=True)
FONT_TITLE = _load_font(13, bold=True)
FONT_SUB = _load_font(11, bold=False)
FONT_TAG = _load_font(10, bold=True)
FONT_STATUS = _load_font(13, bold=False)

# Carefully aligned 4-zone grid with generous spacing (zero overlaps)
NODES: dict[str, NodeBox] = {
    # Zone 1: Left Column — Multi-Format OCR & Safe ZIP Ingestion
    "files": NodeBox("files", "7+ Formats & .ZIP", ".pdf  .png  .docx  .xlsx  .pptx  .md", 36, 116, 250, 74, CYAN, "INPUT"),
    "ocr": NodeBox("ocr", "ZipGuard + RapidOCR", "Anti Zip-Slip/Bomb · ONNX CPU OCR", 36, 224, 250, 74, CYAN, "OCR"),
    "chunk": NodeBox("chunk", "Chunker + FastEmbed", "SHA-256 Dedup · e5-small (384d)", 36, 332, 250, 74, CYAN, "EMBED"),

    # Zone 2: Top Center/Right — Polyglot Open-Source Persistence
    "opensearch": NodeBox("opensearch", "OpenSearch 2.18", "BM25 PT/EN + Lucene HNSW kNN", 356, 116, 260, 78, EMERALD, "APACHE 2.0"),
    "neo4j": NodeBox("neo4j", "Neo4j 5.26 GraphRAG", "Entities · 2-Hop Cypher · Communities", 646, 116, 266, 78, VIOLET, "GRAPH"),
    "redis": NodeBox("redis", "Redis 7", "Short-Term Window · O(1) Cache", 942, 116, 262, 78, ROSE, "SHORT-TERM"),
    "postgres": NodeBox("postgres", "PostgreSQL 16", "3-Tier Memory · Ebbinghaus · Profile", 942, 224, 262, 78, ROSE, "LONG-TERM"),

    # Zone 3: Middle-Bottom — LangGraph Conversational Agent
    "gateway": NodeBox("gateway", "FastAPI Gateway", "O(|T|) PII Vault + Anti-Injection", 356, 294, 248, 76, AMBER, "REST / SSE"),
    "memory_node": NodeBox("memory_node", "Memory & Router", "Ebbinghaus R=e^(-t/S) · SIMD MMR", 630, 294, 256, 76, INDIGO, "LANGGRAPH"),
    "rrf": NodeBox("rrf", "Tri-Modal RRF", "HyDE · O(N log K) Heap · Compress", 356, 424, 260, 76, TEAL, "FUSION"),
    "llm": NodeBox("llm", "Ollama qwen2.5", "Grounded Citations · Faithfulness 1.0", 654, 424, 266, 76, AMBER, "LOCAL CPU"),
    "persist": NodeBox("persist", "persist_memory", "Spaced-Repetition Boost + Profile", 950, 424, 254, 76, ROSE, "UPDATE"),

    # Zone 4: Bottom Strip — Resource-Level Observability & Eval
    "phoenix": NodeBox("phoenix", "Arize Phoenix (:6006)", "OpenTelemetry Span Trees per Node", 36, 560, 360, 74, VIOLET, "TRACES"),
    "grafana": NodeBox("grafana", "Prometheus + Grafana (:3000)", "Memory / BM25 / kNN / Graph Counters", 436, 560, 376, 74, EMERALD, "METRICS"),
    "eval": NodeBox("eval", "4-Way RAG Eval Suite", "Recall@5: 1.00 · MRR: 0.93 · NDCG: 0.95", 852, 560, 352, 74, CYAN, "BENCHMARK"),
}

# Static structural connectors: (from_id, to_id, polyline_points)
EDGES: dict[str, tuple[list[tuple[int, int]], tuple[int, int, int]]] = {
    "files->ocr": ([(161, 190), (161, 224)], CYAN),
    "ocr->chunk": ([(161, 298), (161, 332)], CYAN),
    "chunk->opensearch": ([(286, 369), (322, 369), (322, 155), (356, 155)], EMERALD),
    "chunk->neo4j": ([(286, 354), (310, 354), (310, 100), (779, 100), (779, 116)], VIOLET),

    "gateway->memory_node": ([(604, 332), (630, 332)], AMBER),
    "redis->memory_node": ([(942, 155), (924, 155), (924, 320), (886, 320)], ROSE),
    "postgres->memory_node": ([(942, 263), (912, 263), (912, 344), (886, 344)], ROSE),

    "memory_node->opensearch": ([(670, 294), (670, 232), (486, 232), (486, 194)], EMERALD),
    "memory_node->neo4j": ([(779, 294), (779, 194)], VIOLET),
    "opensearch->rrf": ([(430, 194), (430, 262), (336, 262), (336, 462), (356, 462)], EMERALD),
    "neo4j->rrf": ([(740, 194), (740, 248), (618, 248), (618, 410), (486, 410), (486, 424)], VIOLET),

    "rrf->llm": ([(616, 462), (654, 462)], TEAL),
    "llm->persist": ([(920, 462), (950, 462)], AMBER),
    "persist->postgres": ([(1073, 424), (1073, 302)], ROSE),

    "agent->phoenix": ([(420, 500), (420, 528), (216, 528), (216, 560)], VIOLET),
    "agent->grafana": ([(624, 500), (624, 560)], EMERALD),
    "agent->eval": ([(820, 500), (820, 528), (1028, 528), (1028, 560)], CYAN),
}

PHASES = [
    {
        "badge": "PHASE 1/4  ·  INGESTION & ONNX OCR",
        "accent": CYAN,
        "caption": "Safe recursive .zip unpacking + RapidOCR ONNX (scanned PDF & PNG) -> semantic chunks indexed into OpenSearch & Neo4j.",
        "active_nodes": {"files", "ocr", "chunk", "opensearch", "neo4j"},
        "active_edges": ["files->ocr", "ocr->chunk", "chunk->opensearch", "chunk->neo4j"],
    },
    {
        "badge": "PHASE 2/4  ·  GUARDRAILS & COGNITIVE MEMORY",
        "accent": ROSE,
        "caption": "Single-pass O(|T|) PII/injection guard -> loads Redis working memory + PostgreSQL Ebbinghaus/MMR long-term memories & profile.",
        "active_nodes": {"gateway", "memory_node", "redis", "postgres"},
        "active_edges": ["gateway->memory_node", "redis->memory_node", "postgres->memory_node"],
    },
    {
        "badge": "PHASE 3/4  ·  TRI-MODAL HYBRID & GRAPHRAG",
        "accent": EMERALD,
        "caption": "Parallel asyncio.gather across OpenSearch (BM25 + HyDE HNSW kNN) & Neo4j 2-hop GraphRAG -> Weighted RRF + Min-Heap Reranker.",
        "active_nodes": {"memory_node", "opensearch", "neo4j", "rrf"},
        "active_edges": ["memory_node->opensearch", "memory_node->neo4j", "opensearch->rrf", "neo4j->rrf"],
    },
    {
        "badge": "PHASE 4/4  ·  SYNTHESIS, MEMORY BOOST & OBSERVABILITY",
        "accent": AMBER,
        "caption": "Local Ollama qwen2.5:1.5b generates cited answer (Faithfulness 1.00) -> reinforces Ebbinghaus memory -> exports OTel & Prometheus metrics.",
        "active_nodes": {"rrf", "llm", "persist", "postgres", "phoenix", "grafana", "eval"},
        "active_edges": ["rrf->llm", "llm->persist", "persist->postgres", "agent->phoenix", "agent->grafana", "agent->eval"],
    },
]


def _s(val: int | float) -> int:
    return int(round(val * SCALE))


def _blend(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def _polyline_point(points: list[tuple[int, int]], progress: float) -> tuple[float, float]:
    seg_lengths: list[float] = []
    total = 0.0
    for i in range(len(points) - 1):
        dx = points[i + 1][0] - points[i][0]
        dy = points[i + 1][1] - points[i][1]
        length = (dx * dx + dy * dy) ** 0.5
        seg_lengths.append(length)
        total += length
    if total == 0.0:
        return float(points[0][0]), float(points[0][1])

    target = max(0.0, min(1.0, progress)) * total
    acc = 0.0
    for i, length in enumerate(seg_lengths):
        if acc + length >= target or i == len(seg_lengths) - 1:
            local_t = (target - acc) / max(1e-6, length)
            x = points[i][0] + (points[i + 1][0] - points[i][0]) * local_t
            y = points[i][1] + (points[i + 1][1] - points[i][1]) * local_t
            return x, y
        acc += length
    return float(points[-1][0]), float(points[-1][1])


def _draw_arrowhead(draw: ImageDraw.ImageDraw, p1: tuple[int, int], p2: tuple[int, int], color: tuple[int, int, int]) -> None:
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dist = (dx * dx + dy * dy) ** 0.5
    if dist < 1e-3:
        return
    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux
    size = 7.0
    tip = (_s(p2[0]), _s(p2[1]))
    left = (_s(p2[0] - ux * size + px * (size * 0.55)), _s(p2[1] - uy * size + py * (size * 0.55)))
    right = (_s(p2[0] - ux * size - px * (size * 0.55)), _s(p2[1] - uy * size - py * (size * 0.55)))
    draw.polygon([tip, left, right], fill=color)


def _draw_node(draw: ImageDraw.ImageDraw, node: NodeBox, active: bool, pulse: float) -> None:
    x0, y0, x1, y1 = _s(node.x), _s(node.y), _s(node.right), _s(node.bottom)
    r = _s(10)

    if active:
        glow_col = _blend(BG, node.accent, 0.25 + 0.20 * pulse)
        draw.rounded_rectangle(
            [x0 - _s(4), y0 - _s(4), x1 + _s(4), y1 + _s(4)],
            radius=r + _s(4),
            fill=glow_col,
        )

    fill_col = CARD_ACTIVE_BG if active else CARD_BG
    border_col = _blend(CARD_BORDER, node.accent, 0.85 if active else 0.30)
    border_w = _s(2.4 if active else 1.3)

    draw.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=fill_col, outline=border_col, width=border_w)

    # Left accent bar
    bar_col = node.accent if active else _blend(CARD_BORDER, node.accent, 0.45)
    draw.rounded_rectangle([x0 + _s(5), y0 + _s(10), x0 + _s(9), y1 - _s(10)], radius=_s(2), fill=bar_col)

    # Tag pill on top-right
    if node.tag:
        bbox = draw.textbbox((0, 0), node.tag, font=FONT_TAG)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        px1 = x1 - _s(10)
        px0 = px1 - tw - _s(12)
        py0 = y0 + _s(8)
        py1 = py0 + th + _s(6)
        pill_bg = _blend(CARD_BG, node.accent, 0.28 if active else 0.14)
        draw.rounded_rectangle([px0, py0, px1, py1], radius=_s(4), fill=pill_bg)
        draw.text((px0 + _s(6), py0 + _s(2)), node.tag, fill=node.accent, font=FONT_TAG)

    draw.text((x0 + _s(18), y0 + _s(14)), node.title, fill=TEXT_PRIMARY, font=FONT_TITLE)
    draw.text((x0 + _s(18), y0 + _s(42)), node.subtitle, fill=TEXT_MUTED, font=FONT_SUB)


def _render_frame(phase_idx: int, local_step: int, steps_per_phase: int) -> Image.Image:
    phase = PHASES[phase_idx]
    t = local_step / max(1, steps_per_phase - 1)
    pulse = 0.5 + 0.5 * (1.0 - abs(2.0 * ((local_step % 12) / 12.0) - 1.0))

    canvas = Image.new("RGB", (_s(WIDTH), _s(HEIGHT)), BG)
    draw = ImageDraw.Draw(canvas)

    # Subtle background dot grid
    for gx in range(20, WIDTH, 28):
        for gy in range(74, HEIGHT - 54, 28):
            draw.ellipse([_s(gx - 1), _s(gy - 1), _s(gx + 1), _s(gy + 1)], fill=GRID_DOT)

    # Top header bar
    draw.rectangle([0, 0, _s(WIDTH), _s(64)], fill=HEADER_BG)
    draw.line([0, _s(64), _s(WIDTH), _s(64)], fill=CARD_BORDER, width=_s(1))
    draw.text((_s(28), _s(14)), "llm-agentic-graphrag", fill=TEXT_PRIMARY, font=FONT_H1)
    draw.text((_s(28), _s(41)), "100% Open-Source Tri-Modal GraphRAG · Multi-Format ONNX OCR · 3-Tier Cognitive Memory", fill=TEXT_MUTED, font=FONT_SUB)

    # Phase badge pill top-right
    badge = str(phase["badge"])
    accent: tuple[int, int, int] = phase["accent"]  # type: ignore[assignment]
    bb = draw.textbbox((0, 0), badge, font=FONT_H2)
    bw = bb[2] - bb[0]
    bx1 = _s(WIDTH - 24)
    bx0 = bx1 - bw - _s(28)
    draw.rounded_rectangle(
        [bx0, _s(16), bx1, _s(48)],
        radius=_s(8),
        fill=_blend(HEADER_BG, accent, 0.22),
        outline=accent,
        width=_s(1.5),
    )
    draw.text((bx0 + _s(14), _s(24)), badge, fill=accent, font=FONT_H2)

    # Zone labels
    draw.text((_s(36), _s(76)), "INGESTION & OCR PIPELINE", fill=CYAN, font=FONT_TAG)
    draw.text((_s(356), _s(76)), "POLYGLOT OPEN-SOURCE PERSISTENCE (OPENSEARCH · NEO4J · REDIS · POSTGRES)", fill=EMERALD, font=FONT_TAG)
    draw.text((_s(356), _s(272)), "LANGGRAPH CONVERSATIONAL AGENT WORKFLOW", fill=AMBER, font=FONT_TAG)
    draw.text((_s(36), _s(536)), "RESOURCE-LEVEL OBSERVABILITY & 4-WAY RAG EVALUATION", fill=VIOLET, font=FONT_TAG)

    active_edges: list[str] = phase["active_edges"]  # type: ignore[assignment]
    active_nodes: set[str] = phase["active_nodes"]  # type: ignore[assignment]

    # Draw inactive edges first, then active edges on top
    for edge_name, (pts, col) in EDGES.items():
        is_active = edge_name in active_edges
        line_col = col if is_active else _blend(BG, CARD_BORDER, 0.70)
        line_w = _s(2.6 if is_active else 1.4)
        scaled_pts = [(_s(x), _s(y)) for x, y in pts]
        draw.line(scaled_pts, fill=line_col, width=line_w, joint="curve")
        _draw_arrowhead(draw, pts[-2], pts[-1], line_col)

    # Draw all nodes
    for node in NODES.values():
        _draw_node(draw, node, active=node.id in active_nodes, pulse=pulse)

    # Animate glowing data packets traveling along active edges (2 staggered pulses per edge)
    for edge_name in active_edges:
        pts, col = EDGES[edge_name]
        for offset in (0.0, 0.5):
            prog = (t * 1.5 + offset) % 1.0
            px, py = _polyline_point(pts, prog)
            for rad, alpha in ((11, 0.25), (7.5, 0.55), (4.5, 1.0)):
                orb_col = _blend(BG, col if alpha < 1.0 else (255, 255, 255), alpha)
                draw.ellipse(
                    [_s(px - rad), _s(py - rad), _s(px + rad), _s(py + rad)],
                    fill=orb_col,
                )

    # Bottom status bar with progress indicator
    draw.rectangle([0, _s(HEIGHT - 54), _s(WIDTH), _s(HEIGHT)], fill=FOOTER_BG)
    draw.line([0, _s(HEIGHT - 54), _s(WIDTH), _s(HEIGHT - 54)], fill=CARD_BORDER, width=_s(1))
    draw.ellipse([_s(26), _s(HEIGHT - 33), _s(38), _s(HEIGHT - 21)], fill=accent)
    draw.text((_s(50), _s(HEIGHT - 36)), str(phase["caption"]), fill=TEXT_PRIMARY, font=FONT_STATUS)

    # Phase progress bar along very bottom
    total_progress = (phase_idx + t) / len(PHASES)
    draw.rectangle([0, _s(HEIGHT - 4), _s(WIDTH * total_progress), _s(HEIGHT)], fill=accent)

    return canvas.resize((WIDTH, HEIGHT), resample=Image.Resampling.LANCZOS)


def generate_gif(output_path: Path, preview_dir: Path | None = None) -> Path:
    steps_per_phase = 18  # 72 frames total @ ~10 FPS = 7.2s silky loop
    rgb_frames: list[Image.Image] = []

    for phase_idx in range(len(PHASES)):
        for step in range(steps_per_phase):
            img = _render_frame(phase_idx, step, steps_per_phase)
            if preview_dir is not None and step == 8:
                preview_dir.mkdir(parents=True, exist_ok=True)
                img.save(preview_dir / f"phase_{phase_idx + 1}.png")
            rgb_frames.append(img)

    # Build a single shared 128-color palette across all 4 phases for dramatic GIF delta-frame compression
    sample_strip = Image.new("RGB", (WIDTH, HEIGHT * len(PHASES)))
    for i in range(len(PHASES)):
        sample_strip.paste(rgb_frames[i * steps_per_phase + 8], (0, i * HEIGHT))
    shared_palette = sample_strip.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)

    frames = [frame.quantize(palette=shared_palette, dither=Image.Dither.NONE) for frame in rgb_frames]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
        optimize=True,
    )
    return output_path


if __name__ == "__main__":
    out = generate_gif(
        output_path=Path("docs/assets/architecture_flow.gif"),
        preview_dir=Path("/home/cayoneves/.gemini/antigravity/brain/51a3fc57-9e14-4ae4-a06e-dbb64a1f4d5c/scratch/gif_previews"),
    )
    print(f"Generated {out} ({out.stat().st_size / 1024:.1f} KB)")
