# Paper Research Agent

一个面向研究生、可独立运行的论文研究 Agent。项目使用独立的源码、SQLite、Chroma、Tantivy 索引与 `data/` 目录，不依赖其他论文阅读项目。

## 已实现的垂直链路

- PDF → SHA-256/稳定 UUID → 去重 → PyMuPDF 文本与元数据解析；
- 章节识别，失败时回退到页级；章节 parent 与段落/语义窗口 child chunk；
- BGE-M3 dense/Chroma + chunk BM25 + rank-only RRF + parent context expansion；
- paper-level 粗筛；显式 document_id 时严格限定目标论文；
- Figure/Table caption 原文检测、保守视觉裁剪、页码/章节/正文引用/跨页分组；
- 单论文 RAG、精读、跨论文 Plan-and-Execute、研究延伸，均有步数/重试/重规划上限；
- LangGraph SQLite checkpointer、三层记忆、证据保真的上下文压缩；
- 状态化幂等删除，清理元数据、chunks、向量、词法索引、PDF、资产、缓存及论文来源记忆；
- JSON/CSV 评测导出、CLI、基础 Streamlit UI、结构化安全日志；
- FakeLLM、FakeEmbedding 和 InMemoryVectorStore 支持完全离线测试。

图表采用视觉保真方案：只用 caption 和正文引用定位，原始裁剪图提供内部信息；不对图表内部强制 OCR，也不生成 Table Markdown。当前裁剪是保守启发式检测，复杂排版可能标记为 `uncertain`。扫描型 PDF 的全文 OCR 尚未实现，会明确抛出 `PdfParsingError`。Milvus/Qdrant 只有配置扩展点，选择时明确抛出 `UnsupportedBackendError`。

## 安装

推荐 Python 3.11：

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
python -m pip install -e ".[dev]"
```

RAGAS 为可选依赖：

```bash
python -m pip install -e ".[evaluation]"
```

复制 `.env.example` 为 `.env` 或在 shell 中配置环境变量。项目不会读取 `.env` 本身，以免隐式加载密钥；可由 shell、容器或部署平台注入：

- `LLM_PROVIDER`
- `LLM_MODEL`
- `LLM_BASE_URL`
- `LLM_API_KEY`
- `EMBEDDING_MODEL`（默认 `BAAI/bge-m3`）
- `EMBEDDING_DEVICE`（默认 `cpu`）

没有 API Key 时使用 `--offline`，不会调用真实 LLM、付费 API 或下载 embedding 模型。

## CLI

```bash
paper-agent --offline health
paper-agent --offline ingest tests/fixtures/example.pdf
paper-agent --offline list
paper-agent --offline ask "这篇论文的方法是什么？" --document-id DOCUMENT_ID
paper-agent --offline delete DOCUMENT_ID
paper-agent --offline evaluate tests/fixtures/evaluation.json --output data/evaluation/result
```

真实模型模式去掉 `--offline`。多论文比较向 `ask` 重复传入 `--document-id`。

## Streamlit

```bash
streamlit run app.py
```

页面支持上传、列表、删除、目标论文选择、提问、Agent 状态、回答、引用和命中图表展示。

## 单独调试 Figure/Table 截图

该命令只运行 PDF 文本层、caption 检测、视觉边界检测和截图，不会启动
SQLite、Chroma、Tantivy、Embedding 或 LLM：

```bash
python main.py extract-media "D:/papers/example.pdf" --output data/media_debug/run1
```

只调试指定页面（页码从 1 开始）：

```bash
python main.py extract-media "D:/papers/example.pdf" \
  --pages "7-9,19-21" --output data/media_debug/pages_7_9_19_21
```

也可以使用独立脚本：

```bash
python scripts/debug_media.py "D:/papers/example.pdf" --pages "7-9"
```

输出包含：

- `crops/<document_id>/*.png`：最终 Figure/Table 原始裁剪；
- `annotated_pages/page_XXXX.png`：在完整 PDF 页面上标出裁剪框，绿色为
  `success`、红色为 `uncertain`；
- `media_assets.json`：编号、caption、页码、边界、状态和图片路径。

只运行图表截图测试：

```bash
pytest tests/integration/test_media_extraction.py -vv
```

## 测试与代码检查

```bash
pytest
ruff check .
python main.py --offline health
```

离线测试不需要 API Key。测试会在 pytest 临时目录创建独立 SQLite、向量和 PDF 数据。

## 架构

业务只依赖 `domain/protocols.py` 中的 LLM、Embedding、Reranker、PDFParser 和 VectorStore 协议。`application.py` 是唯一组合根。

```text
CLI / Streamlit
      ↓
LangGraph routing → direct RAG / bounded close-reading / plan-execute
      ↓
paper coarse filter → dense + BM25 → RRF → parent expansion → evidence check
      ↓
answer synthesis → citation verification → episodic/semantic memory
      ↓
SQLite + Chroma + Tantivy-compatible lexical layer + project file store
```

详细设计、图表限制和评测说明见 `docs/architecture.md`。

## 数据与恢复

运行数据都在本项目的 `data/` 下并被 Git 忽略。LangGraph checkpoint 位于 `data/database/checkpoints.sqlite3`，同一 `thread_id` 可用于恢复。删除状态为 `ACTIVE → DELETING → DELETED`；失败记录 `DELETE_FAILED`，再次执行同一 delete 是安全的。

PeerQA、LitQA2、可选 LFRQA adapter 只接受本地数据路径，不自动下载大型数据集。
