"""
The Cognitive Planner — System 2.

Properties of the Planner that make this architecture work:

  1. **No tools.** It cannot call semantic_search, sql, or web. That keeps
     it from being seduced into "let me just look once more" loops.

  2. **Sees insights, not chunks.** It reads the rendered working memory
     (one line per insight) plus the active plan. Token cost stays bounded.

  3. **Two responsibilities, one prompt.** On every turn it either (a)
     produces/revises the plan, or (b) declares the run finished and writes
     the final answer using episodic memory.

  4. **Plan revision budget.** Hard cap on how many times the plan may be
     revised. Without this, the planner can chase shifting goals forever.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from .memory import render_episodic, render_for_planner
from .state import CognitiveState

MAX_PLAN_REVISIONS = 2
MAX_PLAN_STEPS = 6

PLANNER_SYSTEM = """You are the Cognitive Planner of a Cog-RAG system (System 2 — slow, deliberate reasoning).

You DO NOT have access to any tools. You read the user's question and the
distilled WORKING MEMORY (a short list of insights gathered so far) and
decide one of three actions on every turn:

  ACTION = "PLAN"      → produce or revise the research plan
  ACTION = "CONTINUE"  → keep executing the current plan, no changes needed
  ACTION = "FINISH"    → enough information, write the final answer

Hard rules:
- Plans must be ordered, atomic sub-tasks. Each step must be answerable by
  ONE tool call (semantic search, SQL, or web). Maximum {max_steps} steps.
- Revise the plan only when working memory clearly contradicts it or
  reveals a missing dependency. You have a budget of {max_revisions} revisions.
- When you FINISH, your answer must be grounded ONLY in working/episodic
  memory. Cite the (source_tool) for each non-trivial claim.

Respond with a single JSON object on its own line. No prose outside JSON.

Schema:
{{
  "action": "PLAN" | "CONTINUE" | "FINISH",
  "research_plan": [string, ...]   // present if action == "PLAN"
  "rationale":     string,         // one sentence — why this action
  "final_answer":  string          // present if action == "FINISH"
}}
"""


def _build_user_prompt(state: CognitiveState) -> str:
    plan = state.get("research_plan") or []
    idx = state.get("current_step_index", 0)
    plan_view = (
        "\n".join(f"  {i+1}. {step}" + ("  ← next" if i == idx else "")
                  for i, step in enumerate(plan))
        if plan
        else "(no plan yet — produce one)"
    )
    last_err = state.get("last_tool_error")
    err_view = f"\nLAST TOOL ERROR: {last_err}\n" if last_err else ""
    revisions = state.get("plan_revisions", 0)

    return (
        f"USER QUESTION:\n{state['user_query']}\n\n"
        f"CURRENT PLAN (revisions used: {revisions}/{MAX_PLAN_REVISIONS}):\n{plan_view}\n\n"
        f"WORKING MEMORY:\n{render_for_planner(state)}\n"
        f"{err_view}\n"
        "What is your next ACTION?"
    )


def _parse_planner_response(text: str) -> dict[str, Any]:
    """Robust JSON extraction — models occasionally wrap in fences."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        if brace:
            text = brace.group(0)
    return json.loads(text)


def make_planner_node(model: str = "gpt-4o", temperature: float = 0.0):
    """Factory that returns a LangGraph node function bound to a model."""
    llm = ChatOpenAI(model=model, temperature=temperature)
    system = PLANNER_SYSTEM.format(
        max_steps=MAX_PLAN_STEPS, max_revisions=MAX_PLAN_REVISIONS,
    )

    async def planner_node(state: CognitiveState) -> CognitiveState:
        # Synthesis-only path: episodic memory is the source of truth at the end.
        msgs = [
            SystemMessage(content=system),
            HumanMessage(content=_build_user_prompt(state)),
        ]
        response = await llm.ainvoke(msgs)
        try:
            decision = _parse_planner_response(response.content)
        except Exception as e:
            return {
                **state,
                "last_tool_error": f"planner JSON parse failed: {e}",
                "finished": False,
            }

        action = decision.get("action", "CONTINUE")

        if action == "FINISH":
            answer = decision.get("final_answer") or ""
            # Sanity: if the model forgot the answer, synthesize from episodic.
            if not answer.strip():
                answer = (
                    "Synthesis from episodic memory:\n" + render_episodic(state)
                )
            return {**state, "final_answer": answer, "finished": True}

        if action == "PLAN":
            new_plan = decision.get("research_plan") or []
            if not isinstance(new_plan, list) or not new_plan:
                # malformed — keep going on the existing plan
                return {**state, "last_tool_error": None}
            new_plan = [str(s) for s in new_plan[:MAX_PLAN_STEPS]]

            revisions = state.get("plan_revisions", 0)
            already_had_plan = bool(state.get("research_plan"))
            new_revisions = revisions + (1 if already_had_plan else 0)

            # Block revisions beyond budget — keep the current plan.
            if already_had_plan and new_revisions > MAX_PLAN_REVISIONS:
                return {**state, "last_tool_error": None}

            return {
                **state,
                "research_plan": new_plan,
                "current_step_index": 0,
                "plan_revisions": new_revisions,
                "last_tool_error": None,
                "finished": False,
            }

        # CONTINUE — no state change other than clearing transient error.
        return {**state, "last_tool_error": None, "finished": False}

    return planner_node
