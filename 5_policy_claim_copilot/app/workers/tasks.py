"""
RQ Background Worker Tasks
--------------------------
Functions executed asynchronously inside Python RQ worker processes.
"""

from typing import Any, Dict, Optional

from app.ingestion.indexer import index_policy_document
from app.agent.graph import run_agent_turn


def index_policy_task(file_path: str) -> Dict[str, Any]:
    """
    Background RQ task that chunks, embeds, and indexes a policy file into Qdrant.
    Returns a JSON-serializable summary dict.
    """
    chunks_indexed = index_policy_document(file_path)
    return {
        "status": "indexed",
        "file_path": file_path,
        "chunks_indexed": chunks_indexed,
    }


def run_copilot_task(
    thread_id: str,
    user_message: str,
    image_path: Optional[str] = None,
    user_context: Optional[str] = None,
    submission_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Background RQ task that runs one LangGraph copilot turn (with MongoDB persistence)
    and returns a clean JSON-serializable result dictionary.
    """
    final_state = run_agent_turn(
        thread_id=thread_id,
        user_message=user_message,
        image_path=image_path,
        user_context=user_context,
        submission_date=submission_date,
    )

    return {
        "thread_id": thread_id,
        "route": final_state.get("route"),
        "needs_clarification": bool(final_state.get("needs_clarification", False)),
        "verdict": final_state.get("verdict"),
        "final_response": final_state.get("final_response"),
        "extracted_receipt": final_state.get("extracted_receipt"),
        "audit_result": final_state.get("audit_result"),
        "policy_clauses": final_state.get("policy_clauses", []),
    }
