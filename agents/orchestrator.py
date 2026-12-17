"""Orchestrator: Decision 1 – which specialist agent should handle the question?

It has no data tools. It reads each agent's `description` from the registry and
answers with JSON {"agent": ..., "reason": ...}. Then it hands the question to
that agent and passes the agent's answer back.
"""
import json
from typing import Callable

import ollama

from chat import MODEL, customer
from agents import AGENTS
from agents import service

FALLBACK = "account"


def route(question: str, history: list[dict]) -> dict:
    """Ask the LLM which agent should handle `question`. Returns {"agent", "reason"}."""
    menu = "\n".join(f"- {a.name}: {a.description}" for a in AGENTS.values())
    system = (f"You are the router for a bank assistant. Choose exactly one agent for the user's latest "
              f"question, using the conversation for context (e.g. follow-ups like 'and last week?').\n"
              f"Agents:\n{menu}\n"
              + (f"NOTE: the service agent just asked the customer to confirm a change to their "
                 f"{customer['_pending']['field']}. ONLY if the latest message is a short yes/no-style answer "
                 f"(yes, ok, sure, confirm, no, cancel, don't) route to service. Any other question routes normally.\n"
                 if customer.get("_pending") else "")
              + f'Reply with JSON only: {{"agent": "<one of {", ".join(AGENTS)}>", "reason": "<short reason>"}}')
    recent = history[-6:]  # last few turns are enough for follow-up questions
    msg = ollama.chat(model=MODEL, format="json", options={"temperature": 0},
                      messages=[{"role": "system", "content": system}, *recent,
                                {"role": "user", "content": question}]).message
    try:
        choice = json.loads(msg.content)
        if choice.get("agent") in AGENTS:
            return {"agent": choice["agent"], "reason": choice.get("reason", "")}
    except (json.JSONDecodeError, AttributeError):
        pass
    return {"agent": FALLBACK, "reason": f"router reply unusable ({msg.content!r}); fell back to {FALLBACK}"}


def handle(question: str, history: list[dict], emit: Callable[[dict], None] = lambda e: None) -> str:
    """Full turn: route -> run the chosen agent -> return its answer. Emits events for the UI."""
    service.new_turn()  # lets the service agent tell "staged this turn" from "confirmed later"
    emit({"type": "route_start"})
    decision = route(question, history)
    emit({"type": "route", **decision})
    if customer.get("_pending") and decision["agent"] != "service":
        # the customer moved on without answering: drop the unconfirmed change
        result = service.cancel_pending_change()
        emit({"type": "tool", "agent": "orchestrator", "name": "cancel_pending_change", "args": {}, "result": result})
    answer = AGENTS[decision["agent"]].run(question, history, emit)
    emit({"type": "answer", "agent": decision["agent"], "text": answer})
    return answer
