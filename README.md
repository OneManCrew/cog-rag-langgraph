# Cog-RAG: Cognitive RAG with LangGraph

Companion code for the article:
**[Cognitive RAG: Why ReAct Breaks at Scale, and the System 1 / System 2 Architecture That Fixes It](https://www.onemancrew.dev/blog/cognitive-rag-system-1-system-2-dual-process-reasoning)**

A reference implementation of **Cog-RAG** — a cognitive architecture for retrieval agents that splits the work between a System 2 *Planner*, a System 1 *Execution Worker*, and a managed *Working Memory* of distilled insights.

This is the architectural sequel to **[From RAG to Agentic RAG](https://www.onemancrew.dev/blog/from-rag-to-agentic-rag-multi-agent-search)** — the previous article ended with a Multi-Agent Search Agent that, in production, hits a wall around 5-7 retrieval hops. Cog-RAG is the architecture that breaks through that wall.

---

## The Architecture in 30 Seconds

```
            ┌────────────────┐
   user ───►│  Cognitive     │◄────── revisits every turn
            │  Planner       │        (System 2 — slow)
            │  (no tools)    │
            └────────┬───────┘
                     │ insights only
                     ▼
            ┌────────────────┐
            │ Working Memory │  short-term + episodic
            │  (insights)    │  NEVER raw chunks
            └────────┬───────┘
                     │
                     ▼
            ┌────────────────┐
            │  Execution     │  one step at a time
            │  Worker        │  (System 1 — fast)
            │  semantic/SQL/ │  cognitive compression:
            │  web → insight │  raw output → 1 insight
            └────────────────┘
```

Three rules make this work:

1. The **Planner has no tools**. It only reads working memory, decides whether to PLAN / CONTINUE / FINISH.
2. The **Working Memory holds insights, not chunks**. Raw tool output never reaches the planner.
3. The **Worker compresses every result** into one or two sentences before writing it back. Typical compression ratio: 30-100×.

---

## What's in here

| File | Purpose |
| --- | --- |
| `cog_rag/state.py` | `CognitiveState` — the discipline-enforcing TypedDict + `Insight` dataclass |
| `cog_rag/memory.py` | Working memory render + soft-cap policy + episodic promotion |
| `cog_rag/tools.py` | Semantic (Chroma) + SQL (SQLite) + Web (simulated) engines |
| `cog_rag/planner.py` | The System 2 Planner node — no tools, structured JSON output |
| `cog_rag/executor.py` | The System 1 Worker — routes, executes, compresses |
| `cog_rag/graph.py` | LangGraph wiring + conditional edge |
| `cog_rag/main.py` | End-to-end runnable demo |

---

## Installation

```bash
python -m venv .venv

# Windows
.\.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt

# OpenAI is required for embeddings + the planner/worker LLMs
export OPENAI_API_KEY="sk-..."
```

### Requirements

- Python **3.11+**
- An **OpenAI API key** (used by both LLM calls and `text-embedding-3-small`)
- Internet access for ChromaDB's first-time setup

---

## Run the demo

```bash
python -m cog_rag.main
```

You'll see the planner produce a plan, the executor work through it one step at a time, and the planner re-evaluate after every tool call. Each executor line shows a *compressed insight*, never raw chunks.

Sample output:

```
========================================================================
USER: How many orders has DataLabs placed and what's their total value?
      Also tell me what trends in RAG you can find on the web.
========================================================================

[turn 1] PLANNER → PLAN
          1. Query the database for DataLabs' order count and total value
          2. Search the web for current RAG trends in 2026
[turn 2] EXECUTOR (sql) → DataLabs has 2 orders totalling $80,000.00.
[turn 3] PLANNER → CONTINUE
[turn 4] EXECUTOR (web) → Cog-RAG and self-correcting retrieval are dominant in 2026.
[turn 5] PLANNER → FINISH

------------------------------------------------------------------------
FINAL ANSWER:
DataLabs has placed 2 orders with a combined value of $80,000 (sql).
Current RAG trends in 2026 favour cognitive architectures and self-
correcting retrieval over naive ReAct loops (web).
------------------------------------------------------------------------
```

---

## Where to take this next

- **Replace the simulated web search** with Tavily / Serper / Brave.
- **Swap Chroma for your real vector store** (Qdrant, Pinecone, Weaviate).
- **Make the Worker an MCP client** so the same tools serve every harness in your org. See the article on [the Death of Frameworks](https://www.onemancrew.dev/blog/death-of-frameworks-rise-of-the-harness).
- **Add a reranker** between the SemanticSearchEngine and the compressor — that's where the next ~10 points of accuracy live.

---

## License

MIT.

---

📖 **Read the full article:** [https://www.onemancrew.dev/blog/cognitive-rag-system-1-system-2-dual-process-reasoning](https://www.onemancrew.dev/blog/cognitive-rag-system-1-system-2-dual-process-reasoning)
