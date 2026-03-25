"""
Tools for the Alex Researcher agent — local ChromaDB version.
Replaces calls to the AWS API Gateway ingest endpoint.
"""

import os
import sys
from typing import Dict, Any
from datetime import datetime, UTC
from pathlib import Path

from agents import function_tool

# Add ingest module to path so we can import directly
sys.path.insert(0, str(Path(__file__).parent.parent / "ingest"))
from ingest_local import ingest_document   # ← local ChromaDB ingest


@function_tool
def ingest_financial_document(topic: str, analysis: str) -> Dict[str, Any]:
    """
    Ingest a financial document into the Alex knowledge base (ChromaDB).

    Args:
        topic:    The topic or subject of the analysis (e.g., "AAPL Stock Analysis").
        analysis: Detailed analysis or advice with specific data and insights.

    Returns:
        Dictionary with success status and document ID.
    """
    try:
        result = ingest_document(
            text=analysis,
            metadata={
                "topic":     topic,
                "timestamp": datetime.now(UTC).isoformat(),
            },
        )
        return {
            "success":     True,
            "document_id": result["document_id"],
            "message":     f"Successfully ingested analysis for {topic}",
        }
    except Exception as e:
        return {"success": False, "error": str(e)}