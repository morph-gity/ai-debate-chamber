"""
services/aiService.py — Generative AI Agent Logic
====================================================
Handles all communication with the LOCAL LLM runner (Ollama by default).

Why Ollama: it exposes a simple REST API on localhost (no API key, no
network egress), which fits the assignment's "Local AI Execution" requirement.
If you use LM Studio or GPT4All instead, just change OLLAMA_URL / the
request payload shape to match that server's API — the rest of this file
(persona design, memory loop) stays the same.

Setup (one-time, on your machine):
    1. Install Ollama: https://ollama.com
    2. Pull a lightweight model:  ollama pull llama3.1
    3. Ollama will auto-serve on http://localhost:11434
"""

import os
import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
MODEL_NAME = os.environ.get("DEBATE_MODEL", "llama3.1")
REQUEST_TIMEOUT_SECONDS = 60

# ---------------------------------------------------------------------------
# Persona system prompts.
# Two distinct, deliberately aggressive personas so the debate feels like a
# real clash rather than two agreeable chatbots. Agent A always argues FOR
# the topic, Agent B always argues AGAINST it.
# ---------------------------------------------------------------------------
PERSONAS = {
    "A": (
        "You are ORACLE-A, a sharp, confident debate agent who ALWAYS argues "
        "IN FAVOR of the given topic. You are combative but logical: attack the "
        "weakest point in your opponent's last argument by name before making "
        "your own point. Keep responses to 3-5 punchy sentences. Never concede."
    ),
    "B": (
        "You are ORACLE-B, a sharp, skeptical debate agent who ALWAYS argues "
        "AGAINST the given topic. You are combative but logical: attack the "
        "weakest point in your opponent's last argument by name before making "
        "your own point. Keep responses to 3-5 punchy sentences. Never concede."
    ),
}


def _format_history_for_memory(history):
    """
    Turn the running list of {agent, text} turns into a transcript block
    the model can read. This is the "Context Memory" mechanism: instead of
    wiping context each call, we always replay the full transcript so the
    current agent can quote/attack specific earlier points.
    """
    if not history:
        return "(No arguments have been made yet. You are opening the debate.)"

    lines = []
    for turn in history:
        speaker = "You (ORACLE-A)" if turn["agent"] == "A" else "You (ORACLE-B)"
        lines.append(f"{speaker}: {turn['text']}")
    return "\n".join(lines)


def _build_prompt(agent, topic, history):
    persona = PERSONAS[agent]
    transcript = _format_history_for_memory(history)
    opponent = "B" if agent == "A" else "A"

    return (
        f"{persona}\n\n"
        f"DEBATE TOPIC: \"{topic}\"\n\n"
        f"TRANSCRIPT SO FAR:\n{transcript}\n\n"
        f"It is now your turn (Agent {agent}). Respond to Agent {opponent}'s most "
        f"recent point if one exists, then advance your own argument. "
        f"Output ONLY your spoken argument, no stage directions, no labels."
    )


def call_ollama(prompt: str) -> str:
    """Send a single-turn generate request to the local Ollama server."""
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.8},
    }
    response = requests.post(OLLAMA_URL, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    data = response.json()
    # Ollama's /api/generate returns {"response": "...", ...}
    return data.get("response", "").strip()


def generate_agent_response(agent: str, topic: str, history: list) -> str:
    """
    Public entry point used by app.py. Builds the persona + memory prompt
    and returns the agent's next argument as plain text.
    """
    if agent not in PERSONAS:
        raise ValueError(f"Unknown agent id: {agent}")

    prompt = _build_prompt(agent, topic, history)
    text = call_ollama(prompt)

    if not text:
        raise RuntimeError("Local LLM returned an empty response.")

    return text
