"""Service agent: updates the customer's personal details, with confirmation.

Two-phase write, enforced in code (not only in the prompt):
  1. update_* tools VALIDATE and STAGE a change in customer["_pending"]; nothing is written.
  2. confirm_pending_change() APPLIES it, but only in a LATER turn than the one that staged it,
     so the model cannot stage and confirm without the customer saying yes.
Changes live in memory only: "Reset chat + data" reloads the JSON and undoes them.
"""
import json
import re

from chat import customer
from agents.base import Agent

LANGUAGES = {"en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "kn": "Kannada",
             "mr": "Marathi", "bn": "Bengali", "gu": "Gujarati", "ml": "Malayalam"}

turn = {"n": 0}  # bumped by the orchestrator at the start of every user turn


def new_turn() -> None:
    turn["n"] += 1


def _stage(field: str, new_value) -> str:
    old = customer["profile"].get(field)
    customer["_pending"] = {"field": field, "old": old, "new": new_value, "turn": turn["n"]}
    return json.dumps({"status": "awaiting_confirmation", "field": field, "current": old, "proposed": new_value,
                       "instruction": "Show the customer the current and proposed value and ask them to reply "
                                      "yes to confirm or no to cancel. Do NOT call confirm_pending_change now."})


def update_email(new_email: str) -> str:
    """Propose a new email address. Stages the change; the customer must confirm in their next message.

    Args:
        new_email: The new email address
    """
    new_email = new_email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[a-z]{2,}", new_email):
        return json.dumps({"error": f"'{new_email}' is not a valid email address"})
    return _stage("email", new_email)


def update_phone(new_phone: str) -> str:
    """Propose a new mobile number (10-digit Indian mobile). Stages the change; the customer must confirm.

    Args:
        new_phone: The new mobile number, e.g. 9876543210 or +91 98765 43210
    """
    digits = re.sub(r"\D", "", new_phone)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    if not re.fullmatch(r"[6-9]\d{9}", digits):
        return json.dumps({"error": f"'{new_phone}' is not a valid 10-digit Indian mobile number"})
    return _stage("phone", f"+91-{digits[:5]}-{digits[5:]}")


def update_address(line1: str = "", line2: str = "", city: str = "", state: str = "", pin_code: str = "") -> str:
    """Propose a new postal address. Only pass the parts that change; the rest are kept. Stages the change; the customer must confirm.

    Args:
        line1: House/flat number and building
        line2: Street and area
        city: City
        state: State
        pin_code: 6-digit PIN code
    """
    addr = dict(customer["profile"]["address"])
    changes = {"line1": line1, "line2": line2, "city": city, "state": state, "pinCode": str(pin_code)}
    changes = {k: v.strip() for k, v in changes.items() if v and v.strip()}
    if not changes:
        return json.dumps({"error": "no address parts given"})
    if "pinCode" in changes and not re.fullmatch(r"[1-9]\d{5}", changes["pinCode"]):
        return json.dumps({"error": f"'{changes['pinCode']}' is not a valid 6-digit PIN code"})
    addr.update(changes)
    return _stage("address", addr)


def update_preferred_language(language: str) -> str:
    """Propose a new preferred language for communication. Stages the change; the customer must confirm.

    Args:
        language: Language name or code, e.g. Hindi or hi
    """
    lang = language.strip().lower()
    code = lang if lang in LANGUAGES else next((c for c, n in LANGUAGES.items() if n.lower() == lang), None)
    if not code:
        return json.dumps({"error": f"'{language}' not supported; choose from {', '.join(LANGUAGES.values())}"})
    return _stage("preferredLanguage", code)


def confirm_pending_change() -> str:
    """Apply the staged change. Call ONLY after the customer explicitly said yes to the proposed change."""
    p = customer.get("_pending")
    if not p:
        return json.dumps({"error": "there is no pending change to confirm"})
    if p["turn"] == turn["n"]:
        return json.dumps({"error": "the customer has not confirmed yet; ask them to reply yes or no first"})
    customer["profile"][p["field"]] = p["new"]
    customer.pop("_pending")
    return json.dumps({"status": "updated", "field": p["field"], "old": p["old"], "new": p["new"]})


def cancel_pending_change() -> str:
    """Discard the staged change, e.g. when the customer says no."""
    p = customer.pop("_pending", None)
    return json.dumps({"status": "cancelled", "field": p["field"]} if p else {"error": "no pending change"})


UPDATE_TOOLS = {"update_email", "update_phone", "update_address", "update_preferred_language"}


def _tools_for_state(tools: list) -> list:
    """Offer only the tools that make sense right now:
    - no pending change          -> the update_* tools
    - change staged THIS turn    -> no tools (the agent must now ask the customer)
    - change staged EARLIER turn -> only confirm / cancel
    """
    p = customer.get("_pending")
    if not p:
        return [f for f in tools if f.__name__ in UPDATE_TOOLS]
    if p["turn"] == turn["n"]:
        return []
    return [confirm_pending_change, cancel_pending_change]


def _pending_note() -> str:
    p = customer.get("_pending")
    if not p or p["turn"] == turn["n"]:
        return ""
    return (f"PENDING CHANGE: {p['field']} from {json.dumps(p['old'])} to {json.dumps(p['new'])}. "
            f"The customer's latest message is their answer: if it means yes, call confirm_pending_change; "
            f"otherwise call cancel_pending_change. Always call one of them.")


service_agent = Agent(
    name="service",
    description=("CHANGING personal details (write): requests to change/update email, phone, address, PIN code, "
                 "preferred language, name, date of birth; also yes/no replies to a proposed change."),
    role=("You update the customer's personal details. Process: call the matching update_* tool, then show the "
          "current and proposed value and ask the customer to confirm (yes/no). When the customer then says yes, "
          "call confirm_pending_change; if no, call cancel_pending_change. Never say a change is done unless "
          "confirm_pending_change returned status 'updated'. Name, date of birth, KYC status, segment and home "
          "branch cannot be changed here: tell the customer to visit their branch with documents. "
          "Only state values that a tool returned; never guess current details."),
    tools=[update_email, update_phone, update_address, update_preferred_language,
           confirm_pending_change, cancel_pending_change],
    history_window=0,  # its state is the pending change (in state_note), not the chat; avoids copying old replies
    tool_filter=_tools_for_state,
    state_note=_pending_note,
)
