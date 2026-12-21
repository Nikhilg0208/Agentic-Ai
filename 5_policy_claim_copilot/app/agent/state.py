"""
LangGraph Agent State Schema
----------------------------
Shared state persisted across nodes and across turns via MongoDBSaver.
"""

from typing import Annotated, Any, Dict, List, Literal, Optional
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


RouteType = Literal["vision", "rag_qa", "follow_up"]


class AgentState(TypedDict, total=False):
    """State carried through the Policy & Claim Copilot LangGraph workflow."""

    # Conversation history (appended automatically by LangGraph's add_messages reducer)
    messages: Annotated[List[AnyMessage], add_messages]

    # Per-turn input metadata (image_path is cleared after vision extraction)
    image_path: Optional[str]
    user_context: Optional[str]
    submission_date: Optional[str]

    # Routing & quality control flags
    route: Optional[RouteType]
    needs_clarification: bool

    # Extracted receipt & retrieved policy context (persisted across turns)
    extracted_receipt: Optional[Dict[str, Any]]
    policy_clauses: List[str]

    # Final claim decision & formatted assistant response
    audit_result: Optional[Dict[str, Any]]
    verdict: Optional[str]
    final_response: Optional[str]
