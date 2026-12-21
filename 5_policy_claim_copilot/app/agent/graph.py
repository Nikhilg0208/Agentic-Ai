"""
LangGraph Agent Wiring & MongoDB Checkpointer
---------------------------------------------
Builds the stateful Policy & Claim Copilot graph with:
- Conditional routing (image -> vision, policy question -> rag_qa, follow-up -> responder)
- Readability guardrail routing after vision (blurry -> clarify, clear -> rag -> auditor)
- MongoDBSaver persistence per thread_id across server/process restarts
"""

from typing import Any, Dict, Optional
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.mongodb import MongoDBSaver

from app.config import settings
from app.core.db import get_mongo_client
from app.agent.state import AgentState
from app.agent.nodes import (
    auditor_node,
    clarify_node,
    rag_node,
    rag_qa_node,
    responder_node,
    router_node,
    vision_node,
)


def route_after_router(state: AgentState) -> str:
    """Conditional edge choosing the branch after `router_node`."""
    route = state.get("route")
    if route == "vision":
        return "vision"
    if route == "follow_up":
        return "responder"
    return "rag_qa"


def route_after_vision(state: AgentState) -> str:
    """Conditional edge choosing clarification vs. RAG+Audit after `vision_node`."""
    if state.get("needs_clarification"):
        return "clarify"
    return "rag"


def get_mongo_checkpointer() -> MongoDBSaver:
    """Creates a MongoDBSaver backed by the project's MongoDB client and database."""
    mongo_client = get_mongo_client()
    return MongoDBSaver(
        client=mongo_client,
        db_name=settings.MONGODB_DB_NAME,
    )


def build_agent_graph(checkpointer: Optional[BaseCheckpointSaver] = None):
    """
    Compiles the LangGraph workflow with conditional routing and optional checkpointer.
    """
    builder = StateGraph(AgentState)

    # Register all nodes
    builder.add_node("router", router_node)
    builder.add_node("vision", vision_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("rag", rag_node)
    builder.add_node("auditor", auditor_node)
    builder.add_node("rag_qa", rag_qa_node)
    builder.add_node("responder", responder_node)

    # Entry point
    builder.add_edge(START, "router")

    # Conditional branch after router
    builder.add_conditional_edges(
        "router",
        route_after_router,
        {
            "vision": "vision",
            "rag_qa": "rag_qa",
            "responder": "responder",
        },
    )

    # Conditional branch after vision readability check
    builder.add_conditional_edges(
        "vision",
        route_after_vision,
        {
            "clarify": "clarify",
            "rag": "rag",
        },
    )

    # Remaining deterministic edges
    builder.add_edge("rag", "auditor")
    builder.add_edge("clarify", END)
    builder.add_edge("auditor", END)
    builder.add_edge("rag_qa", END)
    builder.add_edge("responder", END)

    return builder.compile(checkpointer=checkpointer)


def get_copilot_graph():
    """Returns a compiled agent graph attached to the persistent MongoDB checkpointer."""
    return build_agent_graph(checkpointer=get_mongo_checkpointer())


def run_agent_turn(
    thread_id: str,
    user_message: str,
    image_path: Optional[str] = None,
    user_context: Optional[str] = None,
    submission_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes one conversation turn for a given `thread_id` with MongoDB persistence.
    """
    graph = get_copilot_graph()
    config = {"configurable": {"thread_id": thread_id}}

    input_state: AgentState = {
        "messages": [HumanMessage(content=user_message)],
        "image_path": image_path,
        "user_context": user_context,
        "submission_date": submission_date,
    }

    return graph.invoke(input_state, config=config)
