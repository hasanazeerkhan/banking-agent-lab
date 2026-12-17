from agents.account import account_agent
from agents.profile import profile_agent
from agents.service import service_agent
from agents.transactions import transactions_agent

# The registry the orchestrator routes into: name -> Agent
AGENTS = {a.name: a for a in [profile_agent, account_agent, transactions_agent, service_agent]}
