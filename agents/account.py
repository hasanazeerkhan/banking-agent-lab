"""Account agent: the savings account itself – balance, status, interest."""
import json

from chat import customer, inr
from agents.base import Agent


def get_balance() -> str:
    """Get the savings account balance, masked account number and currency."""
    a = customer["account"]
    # pre-formatted: small models misread 10200.0
    return json.dumps({"accountNumberMasked": a["accountNumberMasked"], "balance": inr(a["balance"]),
                       "currency": a["currency"]})


def get_account_status() -> str:
    """Get account status details: type, status, opened on, IFSC, minimum balance, nominee."""
    a = customer["account"]
    keys = ["type", "status", "openedOn", "ifsc", "nominee", "accountNumberMasked"]
    out = {k: a[k] for k in keys if k in a}
    out["minimumBalance"] = inr(a["minimumBalance"])
    return json.dumps(out)


def get_interest_info() -> str:
    """Get the savings account interest rate (per annum) and the current balance it applies to."""
    a = customer["account"]
    return json.dumps({"interestRatePa": a["interestRatePa"], "balance": inr(a["balance"])})


account_agent = Agent(
    name="account",
    description="The savings account: balance, account status, IFSC, minimum balance, nominee, interest rate.",
    role=("You answer questions about the customer's savings account. Quote the balance exactly as the tool "
          "returns it; never calculate it from transactions. You cannot move money; if asked, say transfers "
          "are not available in this assistant."),
    tools=[get_balance, get_account_status, get_interest_info],
)
