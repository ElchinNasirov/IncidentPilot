import os
import uuid
from flask import Flask, render_template, request, jsonify
from langchain_core.messages import HumanMessage
from src.agents.graph import incident_graph

# Resolve the exact absolute path to the root 'IncidentPilot/templates' folder
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")
app = Flask(__name__, template_folder=TEMPLATE_DIR, static_folder=STATIC_DIR)

UPLOAD_FOLDER = os.path.join(BASE_DIR, "data", "diagrams")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/")
def index():
    """Serves the dark-mode SRE IncidentPilot Command Center UI."""
    return render_template("index.html")

@app.route("/api/investigate", methods=["POST"])
def investigate():
    """Starts a new LangGraph investigation and runs until completion or HITL pause."""
    user_query = request.form.get("query", "").strip()
    diagram = request.files.get("diagram")

    if not user_query:
        return jsonify({"error": "Please enter an incident description."}), 400

    # If user uploaded an architecture diagram, save it and mention the path in the prompt
    if diagram and diagram.filename:
        filepath = os.path.join(UPLOAD_FOLDER, diagram.filename)
        diagram.save(filepath)
        user_query += f"\n[Attached Architecture Diagram at: {filepath}]"

    # Generate a unique thread_id for LangGraph's MemorySaver checkpointer
    thread_id = f"inc-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "messages": [HumanMessage(content=user_query)],
        "revision_count": 0,
        "report_approved": False
    }

    steps_executed = []
    for event in incident_graph.stream(initial_state, config=config):
        for node_name in event.keys():
            steps_executed.append(node_name)

    # Check if LangGraph paused at our interrupt_before=["action_tools"] gate
    snapshot = incident_graph.get_state(config)
    if snapshot.next:
        pending_call = next(iter(snapshot.values["messages"][-1].tool_calls))
        return jsonify({
            "status": "PAUSED_FOR_APPROVAL",
            "thread_id": thread_id,
            "steps": steps_executed,
            "pending_action": pending_call["name"],
            "pending_args": pending_call["args"]
        })

    final_msg = snapshot.values["messages"][-1].content
    return jsonify({
        "status": "COMPLETED",
        "thread_id": thread_id,
        "steps": steps_executed,
        "report": final_msg
    })

@app.route("/api/approve", methods=["POST"])
def approve_action():
    """Resumes a paused LangGraph thread after human operator approval."""
    data = request.json
    thread_id = data.get("thread_id")
    approved = data.get("approved", False)

    if not thread_id:
        return jsonify({"error": "Missing thread_id"}), 400

    if not approved:
        return jsonify({"status": "REJECTED", "report": "❌ Remediation action aborted by human operator."})

    config = {"configurable": {"thread_id": thread_id}}
    steps_executed = []

    # Passing None resumes execution from the exact MemorySaver checkpoint!
    for event in incident_graph.stream(None, config=config):
        for node_name in event.keys():
            steps_executed.append(node_name)

    final_msg = incident_graph.get_state(config).values["messages"][-1].content
    return jsonify({
        "status": "COMPLETED",
        "steps": steps_executed,
        "report": final_msg
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
