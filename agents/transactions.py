"""Transactions agent: what money went in and out."""
import json
from collections import defaultdict

from chat import customer, inr
from agents.base import Agent


def list_transactions(category: str = "") -> str:
    """List savings account transactions, optionally filtered by category.

    Args:
        category: Optional category such as food, utilities, income, rent, transfer, interest
    """
    return json.dumps([t for t in customer["transactions"] if not category or t["category"] == category])


def get_transaction(txn_id: str) -> str:
    """Get one transaction by its ID, e.g. T-100101.

    Args:
        txn_id: The transaction ID
    """
    for t in customer["transactions"]:
        if t["txnId"].lower() == txn_id.strip().lower():
            return json.dumps(t)
    return json.dumps({"error": f"no transaction {txn_id}"})


def spending_summary(category: str = "") -> str:
    """Get pre-computed totals: how much was spent or received, overall or for one category. Use for any 'how much' question.

    Args:
        category: Optional category such as food, utilities, income, rent, transfer, interest
    """
    txns = [t for t in customer["transactions"] if not category or t["category"] == category.lower()]
    totals = defaultdict(float)
    for t in txns:
        totals[t["category"]] += t["amount"]
    money_in = sum(t["amount"] for t in txns if t["amount"] > 0)
    money_out = sum(-t["amount"] for t in txns if t["amount"] < 0)
    return json.dumps({"category": category or "all", "transactionCount": len(txns),
                       "byCategory": {k: inr(v) for k, v in totals.items()},
                       "totalReceived": inr(money_in), "totalSpent": inr(money_out)})


transactions_agent = Agent(
    name="transactions",
    description="Transactions: listing payments/credits, a specific transaction, spending by category, totals.",
    role=("You answer questions about the customer's transactions. For totals or 'how much did I spend', "
          "use spending_summary rather than adding numbers yourself."),
    tools=[list_transactions, get_transaction, spending_summary],
)
