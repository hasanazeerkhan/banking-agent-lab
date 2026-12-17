"""Profile agent: who the customer is – name, contact, address, branch."""
import json

from chat import customer
from agents.base import Agent


def get_profile() -> str:
    """Get the customer's basic profile: name, date of birth, customer since, segment, KYC status, preferred language."""
    p = customer["profile"]
    keys = ["firstName", "lastName", "dateOfBirth", "customerSince", "segment", "kycStatus", "preferredLanguage"]
    return json.dumps({k: p[k] for k in keys if k in p})


def get_contact_details() -> str:
    """Get the customer's contact details: email, phone and postal address (with PIN code)."""
    p = customer["profile"]
    return json.dumps({k: p.get(k) for k in ["email", "phone", "address"]})


def get_home_branch() -> str:
    """Get the customer's home branch details (name, IFSC, address)."""
    return json.dumps(customer["profile"].get("homeBranch"))


profile_agent = Agent(
    name="profile",
    description="VIEWING personal details (read-only): questions like what is my email/phone/address/name/DOB/KYC/home branch.",
    role="You answer questions about the customer's personal details, contact information and home branch.",
    tools=[get_profile, get_contact_details, get_home_branch],
)
