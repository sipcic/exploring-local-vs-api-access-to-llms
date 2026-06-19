"""
ticket_api.py

Purpose:
    Provide a FastAPI-based RAG endpoint for IT ticket resolution.

What this API does:
    1. Accepts a new ticket issue as input.
    2. Converts the issue into an embedding vector.
    3. Searches the local FAISS index for the most similar historical ticket.
    4. Sends the historical ticket context to OpenAI.
    5. Returns a practical recommendation based on the similar prior case.

Required files:
    - ticket_index.faiss
    - ticket_mapping.json
    - openai_api_key.txt

Run command:
    uvicorn ticket_api:app --reload

Endpoint:
    POST /ticket/query
"""

import os
import json

import faiss
import numpy as np
from fastapi import FastAPI
from openai import OpenAI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer


# -----------------------------
# Configuration
# -----------------------------

# Embedding model used to convert user queries into vectors.
# This must match the model used in vector_db_build.py.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# FAISS index file created by vector_db_build.py.
INDEX_FILE = "ticket_index.faiss"

# Ticket mapping file created by vector_db_build.py.
MAPPING_FILE = "ticket_mapping.json"

# OpenAI model used to generate the final recommendation.
OPENAI_MODEL = "gpt-4o-mini"

# Number of similar tickets to retrieve.
TOP_K = 1

# Minimum similarity threshold.
# Note: because IndexFlatL2 returns distance, lower values are more similar.
# This threshold should be tuned based on testing.
SIMILARITY_THRESHOLD = 0.75

# -----------------------------
# Initialize FastAPI Application
# -----------------------------

app = FastAPI(
    title="Ticket Resolution RAG API",
    description="Retrieval-Augmented Generation API for IT problem ticket resolution.",
    version="1.0"
)


# -----------------------------
# Health Check Endpoint
# -----------------------------

@app.get("/health")
def health_check():
    """
    Simple health check endpoint.

    Used to confirm that the API is running.
    """
    return {"status": "ok"}


# -----------------------------
# Load Models and Data
# -----------------------------

# Load the same embedding model used to build the FAISS index.
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# Load the FAISS vector index from disk.
index = faiss.read_index(INDEX_FILE)

# Load the ticket mapping.
# JSON stores dictionary keys as strings, so retrieved FAISS indices
# must be converted to strings before lookup.
with open(MAPPING_FILE, "r") as f:
    ticket_mapping = json.load(f)

# Load OpenAI API Key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY environment variable is not set."
    )

# Initialize the OpenAI client.
client = OpenAI(api_key=OPENAI_API_KEY)

# -----------------------------
# Request Model
# -----------------------------

class TicketRequest(BaseModel):
    """
    Request body for the /ticket/query endpoint.

    query:
        Description of the new user issue.

    ticketID:
        Optional current ticket ID.
        This is not required for retrieval but can be passed by the caller
        for traceability or future enhancement.
    """
    query: str
    ticketID: str | None = None


# -----------------------------
# RAG Endpoint
# -----------------------------

@app.post("/ticket/query")
async def query_ticket(request: TicketRequest):
    """
    Retrieve a similar historical ticket and generate a recommended resolution.

    Process:
        1. Read the new issue from the request.
        2. Convert the issue into an embedding.
        3. Search FAISS for the closest historical ticket.
        4. If similarity is acceptable, use the ticket as context.
        5. Ask the LLM to produce a concise recommendation.
    """

    # Extract the user query from the request body.
    query = request.query

    # Convert the new issue into an embedding vector.
    # normalize_embeddings=True must match the index-building process.
    query_embedding = embedding_model.encode(
        [query],
        normalize_embeddings=True
    )

    # Convert the query embedding to float32 for FAISS.
    query_embedding = np.array(query_embedding).astype("float32")

    # Search FAISS for the most similar historical ticket.
    # FAISS returns:
    #   similarities/distances: numeric distance scores
    #   indices: matching vector positions
    similarities, indices = index.search(query_embedding, TOP_K)

    # Extract the best match score and index.
    similarity_score = float(similarities[0][0])
    matched_index = str(indices[0][0])

    # If the closest match is still too far away, do not force a recommendation.
    # Since this uses L2 distance, lower scores are better.
    if similarity_score > SIMILARITY_THRESHOLD:
        return {
            "response": (
                "No sufficiently similar historical ticket was found. "
                "Please investigate the issue manually."
            ),
            "similarity_score": similarity_score
        }

    # Retrieve the full historical ticket using the FAISS result index.
    relevant_ticket = ticket_mapping[matched_index]

    # Build the prompt for the LLM.
    # The model receives both the new issue and the retrieved historical ticket.
    llm_prompt = f"""
You are helping resolve a new IT problem ticket.

New user issue:
{query}

Most relevant historical resolved ticket:
Ticket ID: {relevant_ticket['id']}
Description: {relevant_ticket['description']}
Resolution: {relevant_ticket['resolution']}
Status: {relevant_ticket['status']}

Use the historical ticket as context.
Provide a practical, concise recommendation for the current issue.
Do not claim that the current issue is already resolved.
Present the historical ticket as a similar prior case.
"""

    # Call OpenAI to generate the final recommendation.
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful IT support assistant "
                    "specializing in ticket resolution."
                )
            },
            {
                "role": "user",
                "content": llm_prompt
            }
        ],
        max_tokens=250,
        temperature=0.3
    )

    # Return the generated recommendation, retrieved ticket, and similarity score.
    return {
        "response": response.choices[0].message.content,
        "retrieved_ticket": relevant_ticket,
        "similarity_score": similarity_score
    }