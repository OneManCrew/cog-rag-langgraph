"""
Working memory utilities.

Two policies live here:

  1. `render_for_planner` — what the planner sees. Insights only, capped.
  2. `prune_working_memory` — when working memory grows past a soft cap,
     promote older items into episodic memory and drop them from the
     planner's view. This is the cognitive equivalent of context compaction.
"""

from __future__ import annotations

from .state import CognitiveState, Insight


WORKING_MEMORY_SOFT_CAP = 12  # insights, not tokens


def render_for_planner(state: CognitiveState) -> str:
    """Format the working memory for the planner prompt."""
    wm = state.get("working_memory", [])
    if not wm:
        return "(working memory is empty — this is the first planning turn)"
    return "\n".join(i.render() for i in wm)


def render_episodic(state: CognitiveState) -> str:
    """Format the full episodic memory for final synthesis."""
    em = state.get("episodic_memory", [])
    if not em:
        return "(no insights gathered)"
    return "\n".join(i.render() for i in em)


def prune_working_memory(state: CognitiveState) -> CognitiveState:
    """Soft-cap policy: keep working memory small for the planner.

    When we exceed the cap, the *oldest* insights get archived into episodic
    memory but stay out of the planner's view. The planner can ask the
    synthesizer to consult episodic memory at the final step.
    """
    wm = list(state.get("working_memory", []))
    em = list(state.get("episodic_memory", []))

    if len(wm) <= WORKING_MEMORY_SOFT_CAP:
        return state

    overflow = len(wm) - WORKING_MEMORY_SOFT_CAP
    promoted = wm[:overflow]
    kept = wm[overflow:]

    em.extend(promoted)
    return {
        **state,
        "working_memory": kept,
        "episodic_memory": em,
    }


def append_insight(state: CognitiveState, insight: Insight) -> CognitiveState:
    """Append an insight to BOTH working memory (planner view) and episodic
    archive, then enforce the soft cap."""
    wm = list(state.get("working_memory", []))
    em = list(state.get("episodic_memory", []))
    wm.append(insight)
    em.append(insight)
    new_state: CognitiveState = {
        **state,
        "working_memory": wm,
        "episodic_memory": em,
    }
    return prune_working_memory(new_state)
