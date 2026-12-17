"""Streamlit chat UI for the Demo Bank multi-agent assistant. Run: streamlit run app.py

Layout: chat on the left, live agent flow diagram on the right.
Flow per turn:  User -> Orchestrator (Decision 1: which agent) -> Agent (Decision 2: which tool) -> Tools -> Answer
"""
import json
import time

import streamlit as st

from agents import AGENTS
from agents.orchestrator import handle
from chat import MODEL, customer, inr, list_customer_ids, load_customer

st.set_page_config(page_title="Demo Bank of India Assistant", page_icon="🏦", layout="wide")

ss = st.session_state


def reset_session(customer_id: str) -> None:
    """Log in as a customer (reloads their JSON) and start a fresh chat + flow."""
    load_customer(customer_id)
    ss.customer_id = customer_id
    ss.messages = []   # plain {"role": "user"|"assistant", "content": ...} turns
    ss.events = []     # events of the latest turn, drawn as the flow diagram


# ---------------- flow diagram ----------------
def short(text: str, n: int = 40) -> str:
    text = str(text).replace('"', "'").replace("\n", " ")
    return text if len(text) <= n else text[: n - 1] + "…"


def flow_dot(events: list[dict], question: str, done: bool) -> str:
    """Build a Graphviz DOT graph from one turn's events.

    All four agents are always drawn; the chosen one is highlighted, its tools
    are shown below it, and the tools actually called are green with their order.
    The node currently working is yellow.
    """
    route = next((e for e in events if e["type"] == "route"), None)
    chosen = route["agent"] if route else None
    calls = [e for e in events if e["type"] == "tool"]
    answer = next((e for e in events if e["type"] == "answer"), None)
    last = events[-1]["type"] if events else None

    ACTIVE, DONE, IDLE = "#fde68a", "#bbf7d0", "#f3f4f6"
    lines = ['digraph G {', 'rankdir=TB; nodesep=0.25; ranksep=0.45;',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, color="#9ca3af"];',
             'edge [fontname="Helvetica", fontsize=9, color="#6b7280"];']

    lines.append(f'user [label="👤 User\\n{short(question)}", fillcolor="#dbeafe"];')
    orch_fill = ACTIVE if last == "route_start" else (DONE if route else IDLE)
    orch_label = "🧭 Orchestrator\\n" + (f"→ {chosen}: {short(route['reason'], 45)}" if route else "deciding which agent…")
    lines.append(f'orch [label="{orch_label}", fillcolor="{orch_fill}"];')
    lines.append('user -> orch [label=" question"];')

    lines.append('{ rank=same; ' + " ".join(f"a_{n};" for n in AGENTS) + " }")
    for name in AGENTS:
        if name == chosen:
            fill = DONE if answer else ACTIVE if last in ("route", "llm") else "#e0e7ff"
            step = sum(1 for e in events if e["type"] == "llm")
            lines.append(f'a_{name} [label="🤖 {name} agent\\nLLM calls: {step}", fillcolor="{fill}", penwidth=2, color="#4f46e5"];')
            lines.append(f'orch -> a_{name} [label=" routed", color="#4f46e5", penwidth=2];')
        else:
            lines.append(f'a_{name} [label="{name} agent", fillcolor="white", fontcolor="#9ca3af", style="rounded,dashed"];')
            lines.append(f'orch -> a_{name} [style=dotted, color="#d1d5db", arrowhead=none];')

    if chosen:
        tools = AGENTS[chosen].tools
        if not tools:
            lines.append('t_none [label="(no tools yet)", shape=note, fillcolor="white", fontcolor="#9ca3af"];')
            lines.append(f'a_{chosen} -> t_none [style=dotted];')
        for fn in tools:
            used = [i for i, c in enumerate(calls, 1) if c["name"] == fn.__name__]
            if used:
                c = calls[used[-1] - 1]
                args = ", ".join(f"{k}={v}" for k, v in c["args"].items())
                fill = ACTIVE if (last == "tool" and calls[-1] is c) else DONE
                lines.append(f't_{fn.__name__} [label="🔧 {fn.__name__}({short(args, 25)})\\n← {short(c["result"], 30)}", fillcolor="{fill}", shape=box];')
                lines.append(f'a_{chosen} -> t_{fn.__name__} [label=" #{",#".join(map(str, used))}", color="#16a34a", penwidth=2, dir=both];')
            else:
                lines.append(f't_{fn.__name__} [label="{fn.__name__}", fillcolor="white", fontcolor="#9ca3af", style="rounded,dashed"];')
                lines.append(f'a_{chosen} -> t_{fn.__name__} [style=dotted, color="#d1d5db", arrowhead=none];')

    if answer:
        lines.append(f'ans [label="💬 Answer\\n{short(answer["text"], 45)}", fillcolor="{DONE}"];')
        lines.append(f'a_{chosen} -> ans [label=" reply", color="#16a34a"];')
        lines.append('ans -> user [label=" shown in chat", style=dashed, constraint=false];')
    lines.append("}")
    return "\n".join(lines)


def describe(e: dict) -> str:
    """One readable line per event for the step list under the diagram."""
    t = e["type"]
    if t == "route_start":
        return "🧭 Orchestrator: reading the question, choosing an agent"
    if t == "route":
        return f"🧭 Orchestrator → **{e['agent']}** agent — _{e['reason']}_"
    if t == "llm":
        offered = ", ".join(e.get("tools") or []) or "none"
        return f"🤖 {e['agent']} agent: LLM call #{e['step']} — tools offered: `{offered}`"
    if t == "tool" and e["agent"] == "orchestrator":
        return "🧭 Orchestrator dropped the unconfirmed change (customer moved on)"
    if t == "tool":
        return f"🔧 {e['agent']} agent called `{e['name']}({json.dumps(e['args'])})`"
    if t == "answer":
        return f"💬 {e['agent']} agent answered ({e.get('secs', 0):.1f}s total)"
    return str(e)


def draw_flow(container, events: list[dict], question: str, done: bool) -> None:
    with container.container():
        st.graphviz_chart(flow_dot(events, question, done), use_container_width=True)
        with st.expander("Step-by-step trace", expanded=done):
            for i, e in enumerate(events, 1):
                st.markdown(f"{i}. {describe(e)}")
                if e["type"] == "tool":
                    st.code(e["result"][:1500], language="json")


# ---------------- sidebar ----------------
with st.sidebar:
    ids = list_customer_ids()
    chosen_id = st.selectbox("Logged in as", ids, index=ids.index(ss.get("customer_id", ids[0])))
    if chosen_id != ss.get("customer_id"):
        reset_session(chosen_id)
    elif customer.get("customerId") != chosen_id:  # module reloaded by Streamlit
        load_customer(chosen_id)
    p = customer["profile"]
    st.markdown(f"**{p['firstName']} {p['lastName']}** · {p['address']['city']}, {p['address']['state']}  \n"
                f"{p['segment'].title()} · since {p['customerSince'][:4]}")
    acct = customer["account"]
    st.metric(f"Savings · {acct['accountNumberMasked']}", inr(acct["balance"]),
              help=f"{acct['interestRatePa']}% p.a. · IFSC {acct['ifsc']}")
    if st.button("Reset chat + data"):
        reset_session(chosen_id)
        st.rerun()
    st.divider()
    st.caption(f"model: {MODEL}")
    for a in AGENTS.values():
        st.caption(f"**{a.name}** · tools: {', '.join(f.__name__ for f in a.tools) or '—'}")

chat_col, flow_col = st.columns([1, 1], gap="large")

# ---------------- left: chat ----------------
with chat_col:
    st.subheader("🏦 Demo Bank of India Assistant")
    history = st.container(height=600)
    with history:
        for m in ss.messages:
            st.chat_message(m["role"]).write(m["content"])
    prompt = st.chat_input("Ask about your profile, account, transactions, or update your details…")

# ---------------- right: live flow ----------------
with flow_col:
    st.subheader("🔀 Behind the scenes")
    flow_box = st.empty()
    last_q = next((m["content"] for m in reversed(ss.messages) if m["role"] == "user"), "")
    if ss.events:
        draw_flow(flow_box, ss.events, last_q, done=True)
    else:
        flow_box.info("Ask a question — the flow (orchestrator → agent → tools → answer) will appear here live.")

# ---------------- run one turn ----------------
if prompt:
    prior = list(ss.messages)
    ss.messages.append({"role": "user", "content": prompt})
    ss.events = []
    t0 = time.perf_counter()

    def emit(e: dict) -> None:
        if e["type"] == "answer":
            e["secs"] = time.perf_counter() - t0
        ss.events.append(e)
        draw_flow(flow_box, ss.events, prompt, done=e["type"] == "answer")

    with history:
        st.chat_message("user").write(prompt)
        with st.chat_message("assistant"), st.spinner("Working…"):
            answer = handle(prompt, prior, emit)
    ss.messages.append({"role": "assistant", "content": answer})
    st.rerun()
