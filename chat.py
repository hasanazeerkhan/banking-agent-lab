"""Banking chat loop on local Ollama with tool calling over mock per-customer data."""
import inspect
import json
from pathlib import Path

import ollama

MODEL = "qwen2.5:7b"
CUSTOMERS_DIR = Path(__file__).parent / "data" / "customers"

# The "logged-in" customer's record. Mutated in place by load_customer() so
# modules that imported it keep seeing the current customer.
customer: dict = {}


def list_customer_ids() -> list[str]:
    return sorted(p.stem for p in CUSTOMERS_DIR.glob("*.json"))


def load_customer(customer_id: str) -> dict:
    customer.clear()
    customer.update(json.loads((CUSTOMERS_DIR / f"{customer_id}.json").read_text()))
    return customer


def inr(amount: float) -> str:
    """Format as Indian rupees with lakh/crore grouping, e.g. ₹18,42,500.00."""
    sign, amount = ("-" if amount < 0 else ""), abs(amount)
    whole, frac = f"{amount:.2f}".split(".")
    head, tail = whole[:-3], whole[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:]); head = head[:-2]
    if head:
        groups.insert(0, head)
    return f"{sign}₹{','.join(groups + [tail])}.{frac}"


def build_system() -> str:
    p = customer["profile"]
    return f"""You are the virtual assistant for Demo Bank of India, a mock Indian bank for practice.
You are talking to {p['firstName']} {p['lastName']} (customer {customer['customerId']}), who is already authenticated.
- Be concise and friendly.
- All amounts are in Indian rupees (INR). Write them with the ₹ symbol and Indian digit grouping (e.g. ₹1,25,000).
- The customer has one savings account. Use the tools to look up data; never invent numbers.
- For the balance, quote the "balance" field from get_balance exactly. Never calculate it from transactions.
- You cannot move money; if asked, explain that transfers are not available in this assistant.
- Never ask for passwords, PINs or full card numbers. Do not give investment advice."""


# ---- tools (plain Python functions; Ollama builds schemas from signatures + docstrings) ----
def get_profile() -> str:
    """Get the customer's profile: name, contact details, address (with PIN code), home branch and IFSC."""
    return json.dumps(customer["profile"])


def get_balance() -> str:
    """Get the customer's savings account details: masked number, IFSC, balance, interest rate, minimum balance, status."""
    acct = dict(customer["account"])
    acct["balance"] = inr(acct["balance"])  # pre-formatted: small models misread 10200.0
    return json.dumps(acct)


def list_transactions(category: str = "") -> str:
    """List savings account transactions, optionally filtered by category.

    Args:
        category: Optional category such as food, utilities, income, rent, transfer, interest
    """
    return json.dumps([t for t in customer["transactions"] if not category or t["category"] == category])


TOOLS = {f.__name__: f for f in
         [get_profile, get_balance, list_transactions]}


def call_tool(name: str, args: dict) -> str:
    """Run a tool by name. Drops arguments the tool doesn't accept (small models
    often add extras like account_type) and returns errors as JSON for the model."""
    fn = TOOLS.get(name)
    if not fn:
        return json.dumps({"error": f"unknown tool {name}"})
    params = inspect.signature(fn).parameters
    try:
        return fn(**{k: v for k, v in (args or {}).items() if k in params})
    except Exception as e:
        return json.dumps({"error": str(e)})


def main() -> None:
    ids = list_customer_ids()
    cid = input(f"Log in as which customer? {ids} [{ids[0]}]: ").strip() or ids[0]
    load_customer(cid)
    messages = [{"role": "system", "content": build_system()}]
    print(f"\nDemo Bank assistant — hi {customer['profile']['firstName']}! (type 'quit' to exit)\n")
    while (user := input("You: ").strip()).lower() not in {"quit", "exit"}:
        messages.append({"role": "user", "content": user})
        while True:  # keep going until the model stops calling tools
            msg = ollama.chat(model=MODEL, messages=messages, tools=list(TOOLS.values())).message
            messages.append(msg)
            if not msg.tool_calls:
                break
            for call in msg.tool_calls:
                name, args = call.function.name, call.function.arguments
                print(f"  [tool] {name}({args})")
                result = call_tool(name, args)
                messages.append({"role": "tool", "content": result, "tool_name": name})
        print(f"Bot: {msg.content}\n")


if __name__ == "__main__":
    main()
