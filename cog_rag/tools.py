"""
The three retrieval engines used by the Execution Worker.

These are intentionally minimal — the Cog-RAG architecture is what we're
demonstrating, not the engines themselves. In production, swap them for
your real semantic store, your real SQL warehouse, and a real web API
(Tavily, Serper, Brave).
"""

from __future__ import annotations

import json
import sqlite3
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter


# ---------------------------------------------------------------------------
# Semantic search
# ---------------------------------------------------------------------------

class SemanticSearchEngine:
    def __init__(
        self,
        collection_name: str = "cog_rag_kb",
        embedding_model: str = "text-embedding-3-small",
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ) -> None:
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        self.collection_name = collection_name
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self.vectorstore: Optional[Chroma] = None

    def ingest(self, documents: list[Document]) -> int:
        chunks = self.splitter.split_documents(documents)
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            collection_name=self.collection_name,
        )
        return len(chunks)

    def search(self, query: str, top_k: int = 4) -> str:
        if not self.vectorstore:
            return "Error: no documents ingested."
        results = self.vectorstore.similarity_search_with_relevance_scores(query, k=top_k)
        if not results:
            return f"No results for: {query!r}"
        formatted: list[str] = []
        for i, (doc, score) in enumerate(results, 1):
            src = doc.metadata.get("source", "unknown")
            formatted.append(
                f"[{i}] (score={score:.3f}, source={src})\n{doc.page_content}"
            )
        return "\n\n".join(formatted)


# ---------------------------------------------------------------------------
# SQL search
# ---------------------------------------------------------------------------

class SQLSearchEngine:
    def __init__(self, db_path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row

    def initialize_sample_data(self) -> None:
        c = self.conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY, name TEXT, category TEXT,
                price REAL, stock INTEGER, description TEXT
            )""")
        c.execute("""
            CREATE TABLE IF NOT EXISTS customers (
                id INTEGER PRIMARY KEY, name TEXT, email TEXT,
                tier TEXT, total_orders INTEGER
            )""")
        c.execute("""
            CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY, customer_id INTEGER,
                product_id INTEGER, quantity INTEGER, total_price REAL,
                order_date TEXT, status TEXT
            )""")

        c.executemany(
            "INSERT OR IGNORE INTO products VALUES (?,?,?,?,?,?)",
            [
                (1, "GPU Server A100", "hardware", 15000.0, 23, "NVIDIA A100 80GB"),
                (2, "Vector DB License", "software", 500.0, 999, "ChromaDB Enterprise"),
                (3, "LLM API Credits", "service", 100.0, 9999, "10K GPT-4o calls"),
                (4, "RAG Toolkit Pro", "software", 299.0, 500, "Enterprise RAG toolkit"),
                (5, "Embedding Server", "hardware", 8000.0, 15, "Dedicated embedder"),
            ],
        )
        c.executemany(
            "INSERT OR IGNORE INTO customers VALUES (?,?,?,?,?)",
            [
                (1, "Acme Corp", "acme@example.com", "enterprise", 47),
                (2, "StartupX", "hello@startupx.io", "startup", 12),
                (3, "DataLabs", "info@datalabs.ai", "enterprise", 89),
                (4, "Solo Dev Mike", "mike@dev.com", "individual", 3),
            ],
        )
        c.executemany(
            "INSERT OR IGNORE INTO orders VALUES (?,?,?,?,?,?,?)",
            [
                (1, 1, 1, 2, 30000.0, "2026-04-01", "delivered"),
                (2, 1, 3, 50, 5000.0, "2026-04-05", "delivered"),
                (3, 2, 4, 1, 299.0, "2026-04-10", "shipped"),
                (4, 3, 1, 5, 75000.0, "2026-04-12", "processing"),
                (5, 3, 2, 10, 5000.0, "2026-04-12", "processing"),
                (6, 4, 3, 1, 100.0, "2026-04-15", "delivered"),
            ],
        )
        self.conn.commit()

    def get_schema(self) -> str:
        c = self.conn.cursor()
        c.execute("SELECT sql FROM sqlite_master WHERE type='table'")
        return "\n\n".join(r[0] for r in c.fetchall() if r[0])

    def execute_query(self, sql: str) -> str:
        if not sql.strip().upper().startswith("SELECT"):
            return "Error: only SELECT queries allowed."
        try:
            c = self.conn.cursor()
            c.execute(sql)
            rows = c.fetchall()
            if not rows:
                return "Query returned no results."
            cols = [d[0] for d in c.description]
            out = [f"Columns: {cols}"]
            for r in rows:
                out.append(json.dumps(dict(zip(cols, r))))
            return "\n".join(out)
        except Exception as e:
            return f"SQL error: {e}"


# ---------------------------------------------------------------------------
# Web search (simulated — swap for Tavily/Serper/Brave in production)
# ---------------------------------------------------------------------------

class WebSearchEngine:
    SIMULATED = {
        "rag": [
            ("State of RAG 2026", "https://example.com/state-of-rag-2026",
             "Cognitive RAG and self-correcting retrieval are the dominant patterns "
             "in production systems in 2026, replacing naive ReAct loops."),
            ("Cognitive Architectures for LLM Agents", "https://example.com/cog-arch",
             "Dual-process designs (System 1 / System 2) consistently outperform "
             "single-loop ReAct on multi-hop benchmarks by 15-25 percentage points."),
        ],
        "react": [
            ("Why ReAct Loops Fail at Scale", "https://example.com/react-fail",
             "ReAct degrades after ~5 hops because the model has to plan, "
             "evaluate, and remember simultaneously inside one prompt."),
        ],
        "trends": [
            ("AI Agent Trends 2026", "https://example.com/agent-trends",
             "Working memory management, cognitive compression, and harness-native "
             "planners are the three hottest areas for production agents."),
        ],
    }

    def search(self, query: str) -> str:
        q = query.lower()
        hits: list[tuple[str, str, str]] = []
        for keyword, entries in self.SIMULATED.items():
            if keyword in q:
                hits.extend(entries)
        if not hits:
            return f"No web results for: {query!r}"
        out: list[str] = []
        for i, (title, url, snippet) in enumerate(hits, 1):
            out.append(f"[{i}] {title}\n    {url}\n    {snippet}")
        return "\n\n".join(out)
