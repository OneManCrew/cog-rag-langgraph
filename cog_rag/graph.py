"""
LangGraph wiring for Cog-RAG.

  user_query
      │
      ▼
   ┌────────────┐
   │  Planner   │◄────────────┐ (revise plan, or FINISH)
   │ (System 2) │             │
   └─────┬──────┘             │
         │ continue           │
         ▼                    │
   ┌────────────┐             │
   │  Executor  │  one step   │
   │ (System 1) │  per visit  │
   └─────┬──────┘             │
         └─────────────────────┘

The conditional edge after the planner picks one of:
  - END           → state.finished == True
  - executor      → otherwise

The executor unconditionally returns to the planner, so the planner gets
to look at fresh working memory after every single tool call. This is what
keeps the model from drifting: System 2 reviews System 1's work every turn.
"""

from __future__ import annotations

from typing import Literal

from langgraph.graph import END, StateGraph

from .executor import ExecutionWorker
from .planner import make_planner_node
from .state import CognitiveState
from .tools import SemanticSearchEngine, SQLSearchEngine, WebSearchEngine

MAX_TURNS = 14   # safety bound — planner + executor visits combined


def _route_after_planner(state: CognitiveState) -> Literal["executor", "__end__"]:
    if state.get("finished"):
        return "__end__"
    plan = state.get("research_plan") or []
    idx = state.get("current_step_index", 0)
    if not plan:
        # planner failed to produce a plan — bail rather than loop
        return "__end__"
    if idx >= len(plan):
        # plan exhausted; let planner decide whether to FINISH or revise
        return "__end__"
    return "executor"


def build_cog_rag_graph(
    semantic: SemanticSearchEngine,
    sql: SQLSearchEngine,
    web: WebSearchEngine,
    *,
    planner_model: str = "gpt-4o",
    worker_compression_model: str = "gpt-4o-mini",
):
    """Construct the compiled LangGraph for Cog-RAG."""
    planner = make_planner_node(model=planner_model)
    executor = ExecutionWorker(
        semantic=semantic, sql=sql, web=web,
        compression_model=worker_compression_model,
    )

    graph = StateGraph(CognitiveState)
    graph.add_node("planner", planner)
    graph.add_node("executor", executor)

    graph.set_entry_point("planner")
    graph.add_conditional_edges(
        "planner",
        _route_after_planner,
        {"executor": "executor", "__end__": END},
    )
    # After every tool call, return to the planner. Always.
    graph.add_edge("executor", "planner")

    return graph.compile()
