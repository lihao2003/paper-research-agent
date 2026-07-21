# Architecture and evaluation notes

## Ingestion consistency

SQLite is authoritative. Raw PDF identity uses SHA-256 and a UUIDv5 derived from that hash. `content_hash` has a database unique constraint. `normalized_text_hash` only reports likely near duplicates. Index integrity is checked after each ingestion/reindex.

The first release uses a deterministic BM25 implementation for offline operation and includes a persistent Tantivy rebuild adapter. Production retrieval fuses dense and lexical candidates with RRF, then reranks a wider candidate pool with the local `BAAI/bge-reranker-v2-m3` cross-encoder before applying the final result limit. Production bootstrap can rebuild Tantivy from SQLite without affecting identity. Chroma is the complete current VectorStore adapter. Milvus and Qdrant are declared configuration choices but deliberately fail fast until adapters exist.

## Visual assets

Caption candidates are read from the PDF text layer, checking case variants of Figure/Fig./Table/图/表 and `continued`. Nearby PDF image and drawing geometry is unioned with padding to avoid clipping axes, legends, modules, rows, or subfigures. When geometry is ambiguous, a deliberately larger region is saved and status is `uncertain`. Caption OCR is not included in this release; no OCR is run on visual interiors.

Asset retrieval text combines paper title, section, label, caption, and正文引用. Images are never embedded by BGE-M3. A non-vision LLM returns caption/page/path and must not claim internal values. Cross-page parts retain page-order assets under one `asset_group_id` when the continuation marker is explicit.

Caption candidates are ranked globally per normalized Figure/Table label. Candidates with explicit
caption punctuation and nearby visual geometry are preferred; body-leading forms such as
“Table 6 provides …” are penalized. Table boundaries first use PyMuPDF geometric table detection
without persisting cell structure. Figure boundaries use connected visual components and nearest-side
selection. The standalone `extract-media` command produces both crops and annotated full-page images
without touching database or search indexes.

The annotation format for a small visual gold set should include true page, type, label, caption, bounding box, cross-page flag, and reference locations. Metrics: Figure/Table Detection Recall, Crop Completeness, Crop Purity, Label Accuracy, Caption Accuracy, Caption-Asset Association, reference association, cross-page association, Visual Asset Retrieval Recall, and citation correctness. Internal OCR completeness/Table Markdown accuracy are intentionally excluded.

## Retrieval and Agent bounds

The original query is always retained. Rewrite is limited to three variants and disabled by default. HyDE is an additional dense query only after insufficiency and is disabled by default. RRF combines ranks, never raw vector/BM25 scores. Sparse and multi-vector BGE-M3 modes are extension points, not advertised as implemented.

Direct QA uses retrieve/evaluate/answer/verify. Close reading uses the same recoverable bounded loop. Comparison and extension create finite plan steps; extension prompts require limitation, evidence, change, motivation, expected effect, risk, data, baseline, minimum experiment, ablation, and metrics. All routes stop at configured limits and return `partial` with errors.

### LangChain tool-calling subgraph

LangGraph remains the authoritative orchestration layer. Online OpenAI-compatible models are adapted through LangChain's `ChatOpenAI`; the existing `generate` and `generate_structured` service boundary is retained so answering code remains provider-neutral. Structured output first uses LangChain function calling and falls back to schema-instructed JSON for compatible endpoints without native structured output.

Single-paper close reading can enter a private LangGraph message subgraph backed by LangChain `StructuredTool` definitions and `ToolNode`. The model may choose `retrieve_evidence`, `get_section`, `inspect_media`, and `retrieve_memory`. Tool definitions are created per invocation and capture the application-approved document IDs, so the model cannot expand the paper scope by changing tool arguments.

The tool loop is bounded by `agent.max_tool_rounds`. Tool use is advisory rather than trusted: if the model skips retrieval, returns malformed tool calls, or the subgraph fails, the parent graph performs deterministic evidence retrieval before synthesis. Offline `FakeLLM` has no chat model and therefore keeps the original deterministic close-reading loop. Set `agent.enable_tool_calling: false` to force that behavior for an online provider.

## Evaluation

The built-in offline runner covers retrieval and citation primitives. Optional RAGAS provides Faithfulness, Answer Relevancy, Context Precision/Recall and Answer Correctness when installed. Operational datasets can add routing, task success, plan completion, retries, replans, timeouts, memory precision/recall/conflicts/residue, compression token reduction/quality deltas, P50/P95 latency, embedding/rerank time, tokens, peak VRAM, index size, and delete residue.

Ablation labels are exported for dense-only, BM25-only, hybrid RRF, reranker, rewrite, HyDE, parent expansion, memory, and compression. PeerQA/LitQA2/LFRQA adapters never download data.
