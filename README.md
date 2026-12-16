# IncidentPilot: Autonomous SRE & Incident Response Agent

An enterprise-grade Site Reliability Engineering (SRE) AI agent built with **LangGraph**, **LangChain**, **Chroma DB**, and **Ollama**. IncidentPilot diagnoses microservice outages by correlating server telemetry logs, historical SQLite incident records, Markdown runbooks, and cloud architecture diagrams—while enforcing a **Human-in-the-Loop (HITL)** approval gate before executing infrastructure actions.

## Architecture Flow

<!-- Creates visual graph  -->
```mermaid
graph TD
    Start([User Incident Query]) --> Agent[Agent Reasoning Node]
    Agent --> Router{Route Decision}
    Router -->|Read-Only Telemetry| DiagTools[Diagnostic Tools: Logs / SQL / Runbook RAG / Vision]
    DiagTools --> Agent
    Router -->|High-Stakes Fix| HITL[[HITL Checkpoint Pause]]
    HITL -->|Human Approves| ActionTools[Action Tool: Execute Recovery]
    ActionTools --> Agent
    Router -->|Final Report Drafted| Critic[Critic Reflection Node]
    Critic -->|Revision Needed| Agent
    Critic -->|Approved| End([Verified Incident Report])
```

## Key Engineering Features
* **Stateful Cyclic Orchestration:** Built with `LangGraph` and `MemorySaver` checkpointing for durable pause/resume execution.
* **Human-in-the-Loop Safety Gate:** Uses `interrupt_before=["action_tools"]` to freeze execution and require operator sign-off before running remediation scripts.
* **Self-Critique Reflection Loop:** Audits final incident reports against a strict `Pydantic` schema (`ReportCritique`) to verify log metrics and citations before completion.
* **Multi-Source Tooling:** Combines `Pandas` log anomaly detection, parameterized `SQLite` incident lookups, `Chroma DB` runbook retrieval, and `Llama 3.2 Vision` diagram parsing.

## Quick Start
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:7b
python src/ingestion/generate_mock_data.py
python src/ingestion/build_vector_store.py
python -m src.api.app
```
