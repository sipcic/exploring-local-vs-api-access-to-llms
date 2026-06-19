"""
llm_api.py

Purpose:
    Provide a simple Flask-based REST API wrapper around an OpenAI-hosted
    Large Language Model.

Required environment variable:
    OPENAI_API_KEY

Run command:
    python llm_api.py

Endpoint:
    GET  /health
    POST /generate-text
"""

import json
import os
import requests
from flask import Flask, jsonify, request

# -----------------------------
# Configuration
# -----------------------------

OPENAI_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_PROMPT = "Once upon a time"
DEFAULT_MAX_TOKENS = 100
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 1.0
DEFAULT_STOP_SEQUENCES = ["\n"]
API_PORT = 5000

# -----------------------------
# Load OpenAI API Key
# -----------------------------

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY environment variable is not set.")

# -----------------------------
# Initialize Flask Application
# -----------------------------

app = Flask(__name__)

# -----------------------------
# Health Check Endpoint
# -----------------------------

@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "ok"})


# -----------------------------
# Text Generation Endpoint
# -----------------------------

@app.route("/generate-text", methods=["POST"])
def generate_text():
    data = request.get_json()

    if not data:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    prompt = data.get("prompt", DEFAULT_PROMPT)
    max_tokens = data.get("max_length", DEFAULT_MAX_TOKENS)
    temperature = data.get("temperature", DEFAULT_TEMPERATURE)
    top_p = data.get("top_p", DEFAULT_TOP_P)
    stop = data.get("stop_sequences", DEFAULT_STOP_SEQUENCES)

    if not isinstance(max_tokens, int) or max_tokens <= 0:
        return jsonify({"error": "max_length must be a positive integer"}), 400

    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": OPENAI_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stop": stop
    }

    response = requests.post(
        OPENAI_URL,
        headers=headers,
        json=payload,
        timeout=60
    )

    if response.status_code != 200:
        return jsonify({
            "error": "Failed to fetch completion",
            "status_code": response.status_code,
            "response": response.text
        }), 500

    try:
        response_data = response.json()
        generated_content = response_data["choices"][0]["message"]["content"]

        return jsonify({
            "prompt": prompt,
            "generated_text": generated_content,
            "full_text": prompt + generated_content,
            "usage": response_data.get("usage", {}),
            "model": response_data.get("model"),
            "raw_response": response_data
        })

    except json.JSONDecodeError:
        return jsonify({
            "error": "Failed to parse JSON response",
            "output": response.text
        }), 500

    except KeyError:
        return jsonify({
            "error": "Unexpected response format from OpenAI",
            "raw_response": response.text
        }), 500


# -----------------------------
# Application Entry Point
# -----------------------------

if __name__ == "__main__":
    app.run(debug=True, port=API_PORT)