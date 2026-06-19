"""
vector_db_build.py

Purpose:
    Build a local vector database for historical problem tickets.

What this script does:
    1. Loads historical tickets from tickets.json.
    2. Extracts ticket descriptions.
    3. Converts each description into an embedding vector.
    4. Stores the vectors in a FAISS index.
    5. Saves the FAISS index and ticket mapping for later RAG lookup.

Output files:
    - ticket_index.faiss
    - ticket_mapping.json
"""

import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# -----------------------------
# Configuration
# -----------------------------

# Sentence-transformer model used to convert text into embedding vectors.
# This model must match the model used later by ticket_api.py.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Input file containing historical problem tickets.
JSON_FILE_PATH = "tickets.json"

# Output FAISS vector index file.
INDEX_FILE = "ticket_index.faiss"

# Output JSON file that maps FAISS index positions back to full ticket records.
MAPPING_FILE = "ticket_mapping.json"


# -----------------------------
# Load Embedding Model
# -----------------------------

# Load a pre-trained embedding model from Hugging Face.
# The model converts ticket descriptions into numerical vectors.
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)


# -----------------------------
# Load Ticket Data
# -----------------------------

# Load historical tickets from the JSON file.
# Expected JSON structure:
#
# {
#   "tickets": [
#     {
#       "id": "TICKET-001",
#       "description": "...",
#       "resolution": "...",
#       "status": "Resolved"
#     }
#   ]
# }
with open(JSON_FILE_PATH, "r") as f:
    data = json.load(f)

# Extract the list of tickets from the JSON structure.
tickets = data["tickets"]


# -----------------------------
# Generate Ticket Embeddings
# -----------------------------

# Extract only the ticket descriptions for embedding.
# These descriptions become the searchable content in the vector database.
ticket_descriptions = [ticket["description"] for ticket in tickets]

# Convert ticket descriptions into embedding vectors.
# normalize_embeddings=True makes cosine-style similarity easier to approximate
# when using distance-based search.
ticket_embeddings = embedding_model.encode(
    ticket_descriptions,
    normalize_embeddings=True
)

# Convert embeddings to float32, which FAISS expects.
ticket_embeddings = np.array(ticket_embeddings).astype("float32")


# -----------------------------
# Create FAISS Vector Index
# -----------------------------

# Determine the vector dimension produced by the embedding model.
# For all-MiniLM-L6-v2, this is typically 384.
embedding_dim = ticket_embeddings.shape[1]

# Create a FAISS index using L2 distance.
# IndexFlatL2 is simple and exact: it compares the query vector against all stored vectors.
index = faiss.IndexFlatL2(embedding_dim)

# Add all ticket embeddings to the FAISS index.
index.add(ticket_embeddings)


# -----------------------------
# Save Index and Ticket Mapping
# -----------------------------

# Save the FAISS index to disk.
# This allows ticket_api.py to load the index without rebuilding it each time.
faiss.write_index(index, INDEX_FILE)

# Create a mapping between FAISS vector positions and ticket records.
# FAISS returns numeric positions such as 0, 1, 2, etc.
# This mapping lets the API retrieve the full ticket after a similarity search.
ticket_mapping = {
    i: ticket
    for i, ticket in enumerate(tickets)
}

# Save the mapping to disk.
with open(MAPPING_FILE, "w") as f:
    json.dump(ticket_mapping, f, indent=2)


# -----------------------------
# Completion Message
# -----------------------------

print(f"Ticket vector database created and saved as '{INDEX_FILE}'")
print(f"Ticket mapping saved as '{MAPPING_FILE}'")


