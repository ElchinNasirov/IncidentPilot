from typing import Annotated, TypedDict
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from src.agents.tools import (
    analyze_server_logs,
    query_past_incidents,
    search_engineering_runbooks,
    execute_recovery_action
)
from src.agents.schemas import ReportCritique


# 1. EXPANDED GRAPH STATE: Added 'revision_count' and 'report_approved' for our Reflection loop
class IncidentState(TypedDict):
    messages: Annotated[list, add_messages]
    revision_count: int
    report_approved: bool


# 2. TOOLS & MODELS SETUP
diagnostic_tools = [analyze_server_logs, query_past_incidents, search_engineering_runbooks]
action_tools = [execute_recovery_action]
all_tools = diagnostic_tools + action_tools

llm = ChatOllama(model="qwen2.5:7b", temperature=0)
llm_with_tools = llm.bind_tools(all_tools)

# Bind our Pydantic ReportCritique schema to a dedicated Critic LLM instance
critic_llm = llm.with_structured_output(ReportCritique)

SYSTEM_PROMPT = SystemMessage(content="""
You are IncidentPilot, an autonomous Site Reliability Engineering (SRE) assistant.
Follow this strict investigation workflow when a user reports an outage:
1. First, call `analyze_server_logs` to inspect error rates, latency, and error messages.
2. Second, call `query_past_incidents` to check if the affected service had similar outages before.
3. Third, call `search_engineering_runbooks` using the exact error signature to find the official recovery procedure.
4. Fourth, if a recovery action is required by the runbook, call `execute_recovery_action`.
5. Finally, write a thorough Incident Report citing: exact error counts/peak latency, past incident IDs, the runbook severity tier, and the recovery action taken.
""")


# 3. GRAPH NODES
def agent_reasoning_node(state: IncidentState) -> dict:
    """The Generator/Worker Brain: Calls tools or writes/revises the final incident report."""
    messages_to_send = [SYSTEM_PROMPT] + state["messages"]
    response = llm_with_tools.invoke(messages_to_send)
    return {"messages": [response]}


def critic_review_node(state: IncidentState) -> dict:
    """The Reflector/Critic Node (Module 2): Audits the final report for completeness."""
    print("\n🔍 [NODE: CRITIC REVIEW] Auditing final incident report for missing metrics or citations...")
    latest_report = state["messages"][-1].content
    current_revisions = state.get("revision_count", 0)

    critique_prompt = (
        "Audit the following SRE Incident Report. Verify that it explicitly includes:\n"
        "1. Specific error counts and peak latency from the logs.\n"
        "2. Historical incident IDs (like INC-101) from the database.\n"
        "3. The runbook severity tier and exact recovery action executed.\n\n"
        f"REPORT TO AUDIT:\n{latest_report}"
    )

    # Force Ollama to return a validated ReportCritique Pydantic object
    verdict: ReportCritique = critic_llm.invoke(critique_prompt)

    if verdict.is_approved:
        print("✅ [CRITIC VERDICT]: Report approved! All metrics and citations verified.")
        return {"report_approved": True, "revision_count": current_revisions}
    else:
        print(f"⚠️  [CRITIC VERDICT]: Revision requested -> {verdict.critique_feedback}")
        # Wrap critique inside a HumanMessage so the Agent revises its draft on the next loop
        feedback_msg = HumanMessage(
            content=f"CRITIC FEEDBACK: Your report is incomplete. Please revise it to fix this issue: {verdict.critique_feedback}"
        )
        return {
            "messages": [feedback_msg],
            "report_approved": False,
            "revision_count": current_revisions + 1
        }


diagnostic_tool_node = ToolNode(diagnostic_tools)
action_tool_node = ToolNode(action_tools)


# 4. CONDITIONAL ROUTERS
def route_after_agent(state: IncidentState) -> str:
    """Routes to diagnostic tools, action tools, or the Critic node when text is generated."""
    last_message = state["messages"][-1]

    # If the LLM finished calling tools and wrote a text report, send it to the Critic!
    if not getattr(last_message, "tool_calls", None):
        return "critic"

    first_tool_call = next(iter(last_message.tool_calls))
    if first_tool_call["name"] == "execute_recovery_action":
        return "action_tools"

    return "diagnostic_tools"


def route_after_critic(state: IncidentState) -> str:
    """Ends workflow if Critic approves OR if max revision cap (2) is reached."""
    if state.get("report_approved", False) or state.get("revision_count", 0) >= 2:
        return END
    return "agent"  # Cyclic loop back to revise the report!


# 5. ASSEMBLE & COMPILE GRAPH
workflow = StateGraph(IncidentState)

workflow.add_node("agent", agent_reasoning_node)
workflow.add_node("diagnostic_tools", diagnostic_tool_node)
workflow.add_node("action_tools", action_tool_node)
workflow.add_node("critic", critic_review_node)

workflow.add_edge(START, "agent")
workflow.add_conditional_edges(
    "agent",
    route_after_agent,
    {
        "diagnostic_tools": "diagnostic_tools",
        "action_tools": "action_tools",
        "critic": "critic"
    }
)
workflow.add_edge("diagnostic_tools", "agent")
workflow.add_edge("action_tools", "agent")
workflow.add_conditional_edges(
    "critic",
    route_after_critic,
    {
        "agent": "agent",
        END: END
    }
)

memory = MemorySaver()
incident_graph = workflow.compile(
    checkpointer=memory,
    interrupt_before=["action_tools"]
)


# --- STANDALONE INTERACTIVE TEST ---
if __name__ == "__main__":
    config = {"configurable": {"thread_id": "incident-session-002"}}
    user_query = "Users are reporting failures on payment-gateway. Diagnose the root cause and fix it."
    print(f"=== STARTING INCIDENTPILOT WITH SELF-CRITIQUE ===\nUser: {user_query}\n")

    initial_state: IncidentState = {
        "messages": [HumanMessage(content=user_query)],
        "revision_count": 0,
        "report_approved": False
    }

    for event in incident_graph.stream(initial_state, config=config):
        for node_name, output in event.items():
            print(f"[GRAPH NODE COMPLETED]: {node_name}")

    snapshot = incident_graph.get_state(config)
    if snapshot.next:
        print(f"\n⏸️  [HUMAN-IN-THE-LOOP PAUSE] Graph frozen before node: {snapshot.next}")
        pending_tool_call = next(iter(snapshot.values["messages"][-1].tool_calls))
        print(f"Proposed Action: {pending_tool_call['name']} | Arguments: {pending_tool_call['args']}")

        approval = input("\nType 'yes' to approve and execute this recovery action: ")
        if approval.strip().lower() == "yes":
            for event in incident_graph.stream(None, config=config):
                for node_name, output in event.items():
                    print(f"[GRAPH NODE COMPLETED]: {node_name}")

            final_msg = incident_graph.get_state(config).values["messages"][-1]
            print(f"\n=== FINAL CRITIC-VERIFIED INCIDENT REPORT ===\n{final_msg.content}")
        else:
            print("❌ Action rejected by human operator.")
