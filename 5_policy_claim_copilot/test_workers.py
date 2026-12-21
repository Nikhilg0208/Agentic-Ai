"""
Step 8 Verification Test: Redis + Python RQ Background Workers
------------------------------------------------------------
Verifies that:
1. Redis connection for RQ is healthy.
2. `index_policy_task` executes asynchronously via an RQ worker.
3. `run_copilot_task` handles policy Q&A, receipt audit, and multi-turn follow-up
   asynchronously via RQ workers + MongoDB persistence.

Usage inside Docker:
    docker compose up -d
    docker compose exec app python test_workers.py
"""

import os
import time
import uuid
from typing import Any, Dict

from app.workers import (
    enqueue_copilot_turn,
    enqueue_policy_indexing,
    get_job_status,
    get_rq_redis_connection,
)


def wait_for_job(job_id: str, label: str, timeout_seconds: int = 120) -> Dict[str, Any]:
    """Polls `get_job_status` until the RQ job finishes, fails, or times out."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        info = get_job_status(job_id)
        status = info["status"]
        if status == "finished":
            print(f"[✓] {label} finished (job_id={job_id})")
            return info["result"]
        if status == "failed":
            raise RuntimeError(f"{label} failed (job_id={job_id}): {info['error']}")
        time.sleep(0.5)

    raise TimeoutError(f"{label} did not finish within {timeout_seconds}s (job_id={job_id}).")


def run_step_8_tests() -> None:
    print("=" * 70)
    print("   STEP 8 VERIFICATION: Redis + Python RQ Background Workers")
    print("=" * 70)

    # 1. Verify Redis connection for RQ
    conn = get_rq_redis_connection()
    assert conn.ping() is True
    print("[✓] Connected to Redis for RQ")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    policy_path = os.path.join(base_dir, "data", "sample_expense_policy.txt")
    receipt_path = os.path.join(base_dir, "data", "sample_receipt.png")

    # 2. Enqueue background policy indexing task
    print("\n--- Job 1: Enqueueing policy indexing ---")
    index_job_id = enqueue_policy_indexing(policy_path)
    print(f"Enqueued index_policy_task -> job_id={index_job_id}")
    index_result = wait_for_job(index_job_id, "Policy indexing")
    print(f"Result: {index_result}")
    assert index_result["chunks_indexed"] > 0

    # 3. Enqueue general policy question task
    qa_thread_id = f"rq-qa-{uuid.uuid4().hex[:8]}"
    print(f"\n--- Job 2: Enqueueing general policy Q&A (thread={qa_thread_id}) ---")
    qa_job_id = enqueue_copilot_turn(
        thread_id=qa_thread_id,
        user_message="What is the hotel nightly rate limit in Tokyo?",
    )
    qa_result = wait_for_job(qa_job_id, "Policy Q&A")
    print(f"Route: {qa_result['route']} | Response:\n{qa_result['final_response']}")
    assert qa_result["route"] == "rag_qa"
    assert "350" in (qa_result["final_response"] or "")

    # 4. Enqueue receipt audit task
    claim_thread_id = f"rq-claim-{uuid.uuid4().hex[:8]}"
    print(f"\n--- Job 3: Enqueueing receipt audit (thread={claim_thread_id}) ---")
    audit_job_id = enqueue_copilot_turn(
        thread_id=claim_thread_id,
        user_message="Can I reimburse this dinner receipt?",
        image_path=receipt_path,
        submission_date="2026-11-30",
    )
    audit_result = wait_for_job(audit_job_id, "Receipt audit")
    print(f"Route: {audit_result['route']} | Verdict: {audit_result['verdict']}")
    assert audit_result["route"] == "vision"
    assert audit_result["verdict"] == "PARTIAL"

    # 5. Enqueue follow-up question on the same thread_id
    print(f"\n--- Job 4: Enqueueing follow-up question (thread={claim_thread_id}) ---")
    followup_job_id = enqueue_copilot_turn(
        thread_id=claim_thread_id,
        user_message="Why was part of my receipt rejected?",
    )
    followup_result = wait_for_job(followup_job_id, "Follow-up response")
    print(f"Route: {followup_result['route']} | Response:\n{followup_result['final_response']}")
    assert followup_result["route"] == "follow_up"

    print("\n" + "=" * 70)
    print("  STEP 8 VERIFICATION COMPLETE: All RQ Worker Jobs Passed!")
    print("=" * 70)


if __name__ == "__main__":
    run_step_8_tests()
