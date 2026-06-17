"""
End-to-end Cog-RAG demo.

Run:
    python -m cog_rag.main

Requires:
    OPENAI_API_KEY environment variable.
"""

from __future__ import annotations

import asyncio
import os

from langchain_core.documents import Document

from .graph import MAX_TURNS, build_cog_rag_graph
from .state import CognitiveState
from .tools import SemanticSearchEngine, SQLSearchEngine, WebSearchEngine


KNOWLEDGE_BASE = [
    Document(
        page_content=(
            "Cognitive RAG (Cog-RAG) is an architectural pattern that splits an "
            "agent into a System 2 Planner and a System 1 Execution Worker, "
            "communicating through a managed Working Memory of distilled insights."
        ),
        metadata={"source": "cog_rag_overview.md"},
    ),
    Document(
        page_content=(
            "Working Memory in Cog-RAG holds only compressed insights — never raw "
            "chunks or tool outputs. This bounds the planner's context cost and "
            "prevents lost-in-the-middle failures during long retrieval runs."
        ),
        metadata={"source": "working_memory.md"},
    ),
    Document(
        page_content=(
            "The ReAct loop, introduced by Yao et al. in 2022, interleaves "
            "reasoning and tool use in a single context. Empirically, ReAct "
            "performance degrades after 5-7 hops as the prompt fills with "
            "raw tool output and the model loses track of its plan."
        ),
        metadata={"source": "react_paper.md"},
    ),
    Document(
        page_content=(
            "Dual-process theory (Kahneman) describes human cognition as two "
            "systems: System 1 is fast, automatic, and parallel; System 2 is "
            "slow, deliberate, and serial. Cog-RAG maps Planner→S2, Worker→S1."
        ),
        metadata={"source": "dual_process.md"},
    ),
    Document(
        page_content=(
            "Cognitive compression refers to distilling raw retrieval output "
            "into a single short insight before writing it into working memory. "
            "Typical compression ratios in production Cog-RAG are 30:1 to 100:1."
        ),
        metadata={"source": "compression.md"},
    ),
]


async def run(question: str) -> None:
    semantic = SemanticSearchEngine()
    semantic.ingest(KNOWLEDGE_BASE)

    sql = SQLSearchEngine()
    sql.initialize_sample_data()

    web = WebSearchEngine()

    app = build_cog_rag_graph(semantic, sql, web)

    initial: CognitiveState = {
        "user_query": question,
        "research_plan": [],
        "plan_revisions": 0,
        "current_step_index": 0,
        "working_memory": [],
        "episodic_memory": [],
        "last_tool_error": None,
        "final_answer": None,
        "finished": False,
    }

    print(f"\n{'=' * 72}\nUSER: {question}\n{'=' * 72}\n")

    state = initial
    turn = 0
    async for event in app.astream(initial, {"recursion_limit": MAX_TURNS}):
        for node, payload in event.items():
            turn += 1
            if node == "planner":
                plan = payload.get("research_plan") or []
                if payload.get("finished"):
                    print(f"[turn {turn}] PLANNER → FINISH")
                else:
                    if plan and not state.get("research_plan"):
                        print(f"[turn {turn}] PLANNER → PLAN")
                        for i, step in enumerate(plan, 1):
                            print(f"          {i}. {step}")
                    else:
                        print(f"[turn {turn}] PLANNER → CONTINUE")
            elif node == "executor":
                wm = payload.get("working_memory") or []
                if wm:
                    last = wm[-1]
                    print(f"[turn {turn}] EXECUTOR ({last.source_tool}) → {last.text}")
            state = {**state, **payload}

    print("\n" + "-" * 72)
    print("FINAL ANSWER:")
    print(state.get("final_answer") or "(no answer produced)")
    print("-" * 72 + "\n")


async def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is required")

    questions = [
        "What is Cog-RAG and how does it differ from a classic ReAct agent?",
        "How many orders has DataLabs placed and what's their total value? "
        "Also tell me what trends in RAG you can find on the web.",
    ]
    for q in questions:
        await run(q)


if __name__ == "__main__":
    asyncio.run(main())
