"""
The Execution Worker — System 1.

Properties:

  1. **One step at a time.** Pulls `research_plan[current_step_index]`,
     picks ONE tool, runs it, and writes a single Insight back.

  2. **Cognitive compression.** This is the secret sauce. The raw tool
     output (often 4-16 KB) is passed through a compression prompt that
     extracts ONLY the answer to the current sub-task. Result: 1-2 lines.

  3. **Never speaks to the planner directly.** All communication happens
     through the Insight written into working memory.

  4. **Self-routing.** The worker decides which tool to use based on the
     sub-task language ("query the database" → SQL, "find current
     news" → web, default → semantic). This routing is intentionally
     simple — making it smarter is a Planner job, not a Worker job.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from .memory import append_insight
from .state import CognitiveState, Insight
from .tools import SemanticSearchEngine, SQLSearchEngine, WebSearchEngine


COMPRESSION_SYSTEM = """You are a cognitive compressor. Given a SUB-TASK and the RAW TOOL OUTPUT,
extract ONLY the direct answer to the sub-task in 1-2 short sentences.

Hard rules:
- Maximum ~240 characters.
- No filler ("Based on the results...", "It appears that..."). Plain facts.
- If the raw output does not contain an answer, respond exactly:
  NO_ANSWER: <one-line reason>
- Preserve concrete numbers, names, dates, and IDs verbatim.
"""


def _route(step: str) -> str:
    s = step.lower()
    if any(k in s for k in ["sql", "database", "table", "query the db", "select",
                             "products", "customers", "orders", "stock", "price"]):
        return "sql"
    if any(k in s for k in ["web", "internet", "news", "recent", "current",
                             "trend", "online"]):
        return "web"
    return "semantic"


class ExecutionWorker:
    def __init__(
        self,
        semantic: SemanticSearchEngine,
        sql: SQLSearchEngine,
        web: WebSearchEngine,
        compression_model: str = "gpt-4o-mini",
        sql_planning_model: str = "gpt-4o-mini",
    ) -> None:
        self.semantic = semantic
        self.sql = sql
        self.web = web
        self.compressor = ChatOpenAI(model=compression_model, temperature=0.0)
        self.sql_planner = ChatOpenAI(model=sql_planning_model, temperature=0.0)

    # --- tool execution ----------------------------------------------------

    async def _run_semantic(self, step: str) -> tuple[str, str]:
        return self.semantic.search(step), "semantic"

    async def _run_web(self, step: str) -> tuple[str, str]:
        return self.web.search(step), "web"

    async def _run_sql(self, step: str) -> tuple[str, str]:
        """Translate the natural-language step into SQL, then execute."""
        schema = self.sql.get_schema()
        sql_prompt = (
            "You are a strict SQL generator. Given a database schema and a "
            "natural-language sub-task, output ONE SELECT statement and "
            "NOTHING ELSE — no commentary, no markdown fences.\n\n"
            f"SCHEMA:\n{schema}\n\nSUB-TASK:\n{step}"
        )
        sql_msg = await self.sql_planner.ainvoke([HumanMessage(content=sql_prompt)])
        sql = sql_msg.content.strip().strip("`").strip()
        if sql.lower().startswith("sql"):
            sql = sql[3:].strip()
        return self.sql.execute_query(sql), "sql"

    # --- compression -------------------------------------------------------

    async def _compress(self, step: str, raw: str, source_tool: str) -> Insight:
        compress_msgs = [
            SystemMessage(content=COMPRESSION_SYSTEM),
            HumanMessage(content=f"SUB-TASK:\n{step}\n\nRAW TOOL OUTPUT:\n{raw}"),
        ]
        out = await self.compressor.ainvoke(compress_msgs)
        text = out.content.strip()
        return Insight(step=step, source_tool=source_tool, text=text)

    # --- LangGraph node ----------------------------------------------------

    async def __call__(self, state: CognitiveState) -> CognitiveState:
        plan = state.get("research_plan") or []
        idx = state.get("current_step_index", 0)
        if idx >= len(plan):
            return state

        step = plan[idx]
        route = _route(step)

        try:
            if route == "sql":
                raw, source = await self._run_sql(step)
            elif route == "web":
                raw, source = await self._run_web(step)
            else:
                raw, source = await self._run_semantic(step)
        except Exception as e:
            return {
                **state,
                "current_step_index": idx + 1,
                "last_tool_error": f"{route} tool failed on step {idx}: {e}",
            }

        insight = await self._compress(step, raw, source)
        new_state = append_insight(state, insight)
        return {
            **new_state,
            "current_step_index": idx + 1,
            "last_tool_error": None,
        }
