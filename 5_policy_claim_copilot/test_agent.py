"""
Phase 6 & 7 Verification Test: LangGraph Agent & MongoDB Checkpointer
---------------------------------------------------------------------
Verifies:
1. Conditional routing for a blurry receipt -> clarify_node (NEEDS_CLARIFICATION).
2. Conditional routing for a clear receipt -> vision -> rag -> auditor (PARTIAL).
3. MongoDBSaver persistence across simulated server restart (fresh graph instance,
   same thread_id) for follow-up questions -> responder_node.
4. General text-only policy question on a fresh thread_id -> rag_qa_node.
"""

import os
import uuid

from langchain_core.messages import HumanMessage

from app.config import settings
from app.core.db import get_qdrant_client
from app.ingestion.indexer import index_policy_document
from app.agent.graph import get_copilot_graph, run_agent_turn


def ensure_policy_indexed(base_dir: str) -> None:
    """Indexes sample_expense_policy.txt if the Qdrant collection does not exist yet."""
    client = get_qdrant_client()
    if not client.collection_exists(settings.POLICY_COLLECTION_NAME):
        print("[Setup] Policy collection not found. Indexing sample_expense_policy.txt...")
        sample_policy = os.path.join(base_dir, "data", "sample_expense_policy.txt")
        index_policy_document(sample_policy)
    else:
        print(f"[Setup] Qdrant collection '{settings.POLICY_COLLECTION_NAME}' is ready.")


def run_phase_6_7_tests() -> None:
    print("=" * 70)
    print("   PHASES 6 & 7 VERIFICATION: LangGraph + MongoDB Persistence")
    print("=" * 70)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    ensure_policy_indexed(base_dir)

    claim_thread_id = f"claim-test-{uuid.uuid4().hex[:8]}"
    print(f"\n[Setup] Using persistent thread_id: {claim_thread_id}")

    # Turn 1: Blurry receipt -> should stop at clarify_node
    blurry_path = os.path.join(base_dir, "data", "sample_blurry_receipt.png")
    print("\n--- Turn 1: Uploading blurry receipt ---")
    res_1 = run_agent_turn(
        thread_id=claim_thread_id,
        user_message="Can I reimburse this dinner receipt?",
        image_path=blurry_path,
    )
    print(f"Route: {res_1.get('route')} | Verdict: {res_1.get('verdict')}")
    print(f"Assistant:\n{res_1.get('final_response')}")
    assert res_1.get("route") == "vision"
    assert res_1.get("needs_clarification") is True
    assert res_1.get("verdict") == "NEEDS_CLARIFICATION"

    # Turn 2: Same thread_id, clearer receipt -> vision -> rag -> auditor
    clear_path = os.path.join(base_dir, "data", "sample_receipt.png")
    print("\n--- Turn 2: Uploading clearer receipt on same thread ---")
    res_2 = run_agent_turn(
        thread_id=claim_thread_id,
        user_message="Here is a clearer photo of the receipt.",
        image_path=clear_path,
        submission_date="2026-11-30",
    )
    print(f"Route: {res_2.get('route')} | Verdict: {res_2.get('verdict')}")
    print(f"Assistant:\n{res_2.get('final_response')}")
    assert res_2.get("route") == "vision"
    assert res_2.get("needs_clarification") is False
    assert res_2.get("verdict") == "PARTIAL"

    # Turn 3: Simulate server restart by creating a brand-new graph instance
    # and querying MongoDBSaver with the exact same thread_id
    print("\n--- Turn 3: Simulating restart + asking follow-up question ---")
    fresh_graph = get_copilot_graph()
    res_3 = fresh_graph.invoke(
        {"messages": [HumanMessage(content="Why was part of my receipt rejected?")]},
        config={"configurable": {"thread_id": claim_thread_id}},
    )
    print(f"Route: {res_3.get('route')} | Messages in state: {len(res_3.get('messages', []))}")
    print(f"Assistant:\n{res_3.get('final_response')}")
    assert res_3.get("route") == "follow_up"
    assert res_3.get("audit_result") is not None
    assert len(res_3.get("messages", [])) >= 6

    # Turn 4: Brand-new thread with a general policy question -> rag_qa_node
    qa_thread_id = f"qa-test-{uuid.uuid4().hex[:8]}"
    print(f"\n--- Turn 4: General policy question on new thread ({qa_thread_id}) ---")
    res_4 = run_agent_turn(
        thread_id=qa_thread_id,
        user_message="What is the hotel nightly rate limit in Tokyo?",
    )
    print(f"Route: {res_4.get('route')}")
    print(f"Assistant:\n{res_4.get('final_response')}")
    assert res_4.get("route") == "rag_qa"
    assert "350" in (res_4.get("final_response") or "")

    print("\n" + "=" * 70)
    print("  PHASES 6 & 7 VERIFICATION COMPLETE: All Scenarios Passed!")
    print("=" * 70)


if __name__ == "__main__":
    run_phase_6_7_tests()
