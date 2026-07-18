"""
app.py — API Routing Gateway
=============================
This is the central Flask server. It exposes three endpoints that the
frontend (index.html) calls in sequence to run a full debate:

    POST /api/debate/start   -> creates a new debate session for a topic
    POST /api/debate/turn    -> generates the next agent's argument
    POST /api/debate/judge   -> scores the full transcript with the ML judge

Session state (topic + transcript so far) is kept in a simple in-memory
dict keyed by session_id. This is enough for a local sandbox demo; a
production system would use Redis or a database instead.
"""

import uuid
from flask import Flask, request, jsonify
from flask_cors import CORS

from services.aiService import generate_agent_response
from services.mlJudge import predict_score, judge_debate

app = Flask(__name__)
CORS(app)  # allow the frontend (served from file:// or a different port) to call us

# In-memory session store: { session_id: {"topic": str, "history": [ {agent, text}, ... ] } }
SESSIONS = {}

MAX_TURNS_PER_AGENT = 3  # each agent gets 3 turns -> 6 total turns per debate


@app.route("/api/debate/start", methods=["POST"])
def start_debate():
    """Create a new debate session for a given topic."""
    data = request.get_json(force=True) or {}
    topic = data.get("topic", "").strip()

    if not topic:
        return jsonify({"error": "A debate topic is required."}), 400

    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = {"topic": topic, "history": []}

    return jsonify({
        "session_id": session_id,
        "topic": topic,
        "max_turns": MAX_TURNS_PER_AGENT * 2,
    })


@app.route("/api/debate/turn", methods=["POST"])
def next_turn():
    """
    Generate the next argument in the debate.
    Agent A goes on even-numbered turns (0, 2, 4...), Agent B on odd ones,
    so they alternate. Each call re-sends the running transcript to the
    LLM so the agents can reference / attack prior points (the "memory loop").
    """
    data = request.get_json(force=True) or {}
    session_id = data.get("session_id")

    session = SESSIONS.get(session_id)
    if not session:
        return jsonify({"error": "Unknown session_id. Call /api/debate/start first."}), 404

    turn_index = len(session["history"])
    total_turns = MAX_TURNS_PER_AGENT * 2

    if turn_index >= total_turns:
        return jsonify({"error": "Debate is already complete. Call /api/debate/judge."}), 400

    agent = "A" if turn_index % 2 == 0 else "B"

    try:
        argument_text = generate_agent_response(
            agent=agent,
            topic=session["topic"],
            history=session["history"],
        )
    except Exception as exc:  # local LLM server unreachable, model not pulled, etc.
        return jsonify({"error": f"Local LLM call failed: {exc}"}), 502

    turn_record = {"turn": turn_index, "agent": agent, "text": argument_text}
    session["history"].append(turn_record)

    return jsonify({
        "turn_record": turn_record,
        "is_final_turn": (turn_index + 1) >= total_turns,
    })


@app.route("/api/debate/judge", methods=["POST"])
def judge():
    """
    Run the trained RandomForestRegressor over each agent's combined text
    and return a final verdict: per-agent scores + the winner.
    """
    data = request.get_json(force=True) or {}
    session_id = data.get("session_id")

    session = SESSIONS.get(session_id)
    if not session:
        return jsonify({"error": "Unknown session_id."}), 404

    if not session["history"]:
        return jsonify({"error": "No debate turns to judge yet."}), 400

    try:
        verdict = judge_debate(session["history"])
    except Exception as exc:
        return jsonify({"error": f"ML judging failed: {exc}"}), 500

    return jsonify(verdict)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    # Warm the regression model once at boot so the first judge call isn't slow.
    predict_score("warmup text to pre-train and cache the model", warmup=True)
    app.run(debug=True, port=5000)
