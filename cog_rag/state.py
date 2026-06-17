"""
The Cognitive State.

This is the heart of Cog-RAG. It enforces a strict discipline:

  - The Planner (System 2) only ever sees `working_memory` — a list of
    distilled, one-to-two-line *insights*. It never sees raw chunks.

  - The Executor (System 1) is the only component that touches raw tool
    output. It compresses each result into an Insight before writing back.

  - Episodic memory is a longer-lived archive of insights from the run,
    used for synthesis at the end and for plan revision mid-run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, TypedDict


@dataclass
class Insight:
    """A compressed, planner-ready piece of information.

    NOT a raw chunk. NOT a JSON blob from a tool. A single sentence (or two)
    that answers a specific sub-question, with provenance.
    """
    step: str               # the sub-task this insight resolves
    source_tool: str        # 'semantic' | 'sql' | 'web'
    text: str               # the distilled insight (target: < 240 chars)
    citation: str = ""      # optional: source URL / table / doc id

    def render(self) -> str:
        cite = f" [{self.citation}]" if self.citation else ""
        return f"- ({self.source_tool}) {self.text}{cite}"


class CognitiveState(TypedDict, total=False):
    """LangGraph state for the Cog-RAG run.

    Fields are written by different nodes — the discipline is what makes
    this work, not the data structure itself."""

    # --- input ---
    user_query: str

    # --- planner (System 2) writes these ---
    research_plan: list[str]            # ordered list of sub-tasks
    plan_revisions: int                 # how many times the plan was revised
    current_step_index: int

    # --- executor (System 1) writes these ---
    working_memory: list[Insight]       # short-term, planner-visible insights
    episodic_memory: list[Insight]      # full archive of all insights this run
    last_tool_error: Optional[str]      # transient, planner can react

    # --- output ---
    final_answer: Optional[str]
    finished: bool
