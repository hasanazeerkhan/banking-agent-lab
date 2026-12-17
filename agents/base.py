"""The reusable specialist agent: a name, a system prompt, and its OWN tools.

Every specialist (profile, account, transactions, service) is an instance of
this class. `run()` is Decision 2: the LLM sees only this agent's tools and
decides which to call, looping until it can answer.
"""
import inspect
import json
from dataclasses import dataclass, field
from typing import Callable

import ollama

from chat import MODEL, customer

COMMON_RULES = """- Be concise and friendly.
- All amounts are in Indian rupees (INR); write them with ₹ and Indian digit grouping (e.g. ₹1,25,000).
- Use your tools to look up data; never invent numbers or details.
- Never ask for passwords, PINs or full card numbers. Do not give investment advice."""


@dataclass
class Agent:
    name: str          # e.g. "transactions" – what the orchestrator routes to
    description: str   # one line the orchestrator reads to decide routing
    role: str          # this agent's own instructions
    tools: list[Callable] = field(default_factory=list)
    # Optional hooks for agents whose options depend on state (e.g. a pending change):
    tool_filter: Callable[[list[Callable]], list[Callable]] | None = None  # narrows the tools offered this turn
    state_note: Callable[[], str] | None = None                            # extra line in the system prompt
    history_window: int = 6  # how many prior chat messages this agent sees (0 = only the current question)

    def current_tools(self) -> list[Callable]:
        """The tools the LLM may choose from right now."""
        return self.tool_filter(self.tools) if self.tool_filter else self.tools

    def system_prompt(self) -> str:
        p = customer["profile"]
        return (f"You are the {self.name} specialist at Demo Bank of India (a mock bank for practice).\n"
                f"You are helping {p['firstName']} {p['lastName']} (customer {customer['customerId']}), "
                f"who is already authenticated.\n{self.role}\n{COMMON_RULES}"
                + (f"\n{note}" if self.state_note and (note := self.state_note()) else ""))

    def call_tool(self, name: str, args: dict) -> str:
        """Run one of THIS agent's tools. Unknown tools are refused, extra args dropped."""
        fn = {f.__name__: f for f in self.current_tools()}.get(name)
        if not fn:
            return json.dumps({"error": f"{self.name} agent has no tool {name}"})
        params = inspect.signature(fn).parameters
        try:
            return fn(**{k: v for k, v in (args or {}).items() if k in params})
        except Exception as e:
            return json.dumps({"error": str(e)})

    def run(self, question: str, history: list[dict], emit: Callable[[dict], None]) -> str:
        """Answer `question`. `history` is prior user/assistant turns (for context).

        `emit(event)` reports each step so the UI can draw the flow:
          {"type": "llm",  "agent": ..., "step": n}
          {"type": "tool", "agent": ..., "name": ..., "args": {...}, "result": "..."}
        """
        recent = history[-self.history_window:] if self.history_window else []
        msgs = [{"role": "system", "content": self.system_prompt()}, *recent,
                {"role": "user", "content": question}]
        for step in range(1, 7):  # safety cap on tool-calling rounds
            tools = self.current_tools()
            emit({"type": "llm", "agent": self.name, "step": step, "tools": [f.__name__ for f in tools]})
            msg = ollama.chat(model=MODEL, messages=msgs, tools=tools or None).message
            msgs.append(msg)
            if not msg.tool_calls:
                return msg.content or ""
            for call in msg.tool_calls:
                name, args = call.function.name, call.function.arguments
                result = self.call_tool(name, args)
                emit({"type": "tool", "agent": self.name, "name": name, "args": dict(args or {}),
                      "result": result})
                msgs.append({"role": "tool", "content": result, "tool_name": name})
        return "Sorry, I couldn't complete that request."
