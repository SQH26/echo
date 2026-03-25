"""
Local ingestion module — stores text embeddings into a local ChromaDB vector database.
Replaces: ingest_s3vectors.py (AWS S3 Vectors + SageMaker)
"""

import os
import uuid
import datetime
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

# Load .env from the alex project root
load_dotenv(Path(__file__).parent.parent.parent / ".env", override=True)

# Configuration
CHROMA_DB_PATH = os.environ.get("CHROMA_DB_PATH", "./chroma_db")
INDEX_NAME      = os.environ.get("INDEX_NAME", "financial-research")

# Embedding model (same as SageMaker hosted: all-MiniLM-L6-v2)
_embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# Persistent ChromaDB client
_client     = chromadb.PersistentClient(path=CHROMA_DB_PATH)
_collection = _client.get_or_create_collection(
    name=INDEX_NAME,
    embedding_function=_embed_fn,
    metadata={"hnsw:space": "cosine"},
)


def ingest_document(text: str, metadata: dict | None = None) -> dict:
    """
    Ingest a text document into ChromaDB.

    Args:
        text:     The text content to embed and store.
        metadata: Optional dict with extra fields (e.g. source, category, topic).

    Returns:
        {"success": True, "document_id": "<uuid>"}
    """
    if not text:
        raise ValueError("text is required")

    meta = metadata or {}
    meta["text"]      = text
    meta["timestamp"] = datetime.datetime.utcnow().isoformat()

    vector_id = str(uuid.uuid4())

    _collection.add(
        documents=[text],
        metadatas=[meta],
        ids=[vector_id],
    )

    print(f"[ingest] Stored document {vector_id[:8]}… in collection '{INDEX_NAME}'")
    return {"success": True, "document_id": vector_id}


def lambda_handler(event, context):
    """
    Drop-in replacement for the AWS Lambda handler.
    Accepts the same JSON body:
        {"text": "...", "metadata": {"source": "...", "category": "..."}}
    """
    import json

    try:
        if isinstance(event.get("body"), str):
            body = json.loads(event["body"])
        else:
            body = event.get("body", {}) or event

        text     = body.get("text")
        metadata = body.get("metadata", {})

        if not text:
            return {
                "statusCode": 400,
                "body": json.dumps({"error": "Missing required field: text"}),
            }

        result = ingest_document(text, metadata)

        return {
            "statusCode": 200,
            "body": json.dumps({
                "message": "Document indexed successfully",
                "document_id": result["document_id"],
            }),
        }

    except Exception as e:
        print(f"[ingest] Error: {e}")
        return {
            "statusCode": 500,
            "body": json.dumps({"error": str(e)}),
        }