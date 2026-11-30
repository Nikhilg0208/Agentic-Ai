"""
Phase 5 Verification Test: Claim Auditing Logic
-----------------------------------------------
Verifies:
1. End-to-end Vision -> RAG -> Claim Audit on data/sample_receipt.png (expected: PARTIAL).
2. Guardrail handling on blurry receipt data/sample_blurry_receipt.png (expected: NEEDS_CLARIFICATION).
3. Compliant claim scenario (expected: APPROVED).
4. Late submission past 30-day deadline (expected: REJECTED).
"""

import os
from datetime import date, timedelta

from app.config import settings
from app.core.db import get_qdrant_client
from app.ingestion.indexer import index_policy_document
from app.vision.extractor import extract_receipt_data
from app.vision.schemas import ReceiptData, ReceiptItem
from app.audit.auditor import audit_claim
from app.audit.schemas import ClaimAuditResult


def ensure_policy_indexed(base_dir: str):
    client = get_qdrant_client()
    if not client.collection_exists(settings.POLICY_COLLECTION_NAME):
        print("[Setup] Policy collection not found. Indexing sample_expense_policy.txt...")
        sample_policy = os.path.join(base_dir, "data", "sample_expense_policy.txt")
        index_policy_document(sample_policy)
    else:
        print(f"[Setup] Qdrant collection '{settings.POLICY_COLLECTION_NAME}' is ready.")


def print_audit_result(title: str, result: ClaimAuditResult):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    print(f"Verdict:         {result.verdict}")
    print(f"Total Claimed:   ${result.total_claimed:.2f}")
    print(f"Total Approved:  ${result.total_approved:.2f}")
    print(f"Total Rejected:  ${result.total_rejected:.2f}")

    if result.item_audits:
        print("\nLine-by-Line Breakdown:")
        for item in result.item_audits:
            print(
                f"  - [{item.status}] {item.description}: "
                f"Claimed ${item.claimed_amount:.2f} | Approved ${item.approved_amount:.2f} "
                f"-> {item.reason}"
            )

    if result.policy_citations:
        print("\nPolicy Citations:")
        for citation in result.policy_citations:
            print(f"  * {citation}")

    print(f"\nSummary: {result.summary_explanation}")


def run_phase_5_tests():
    print("=" * 70)
    print("   PHASE 5 VERIFICATION: Claim Auditing Logic")
    print("=" * 70)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    ensure_policy_indexed(base_dir)

    today = date.today().isoformat()

    # Test 1: Clear sample receipt (Vision + RAG + Audit)
    clear_path = os.path.join(base_dir, "data", "sample_receipt.png")
    print("\n[Test 1] Extracting & auditing clear receipt (sample_receipt.png)...")
    clear_receipt = extract_receipt_data(clear_path)
    res_1 = audit_claim(clear_receipt, submission_date="2026-11-30")
    print_audit_result("TEST 1: Dinner Receipt with Wine (Expected: PARTIAL)", res_1)

    # Test 2: Blurry receipt guardrail
    blurry_path = os.path.join(base_dir, "data", "sample_blurry_receipt.png")
    print("\n[Test 2] Extracting & auditing blurry receipt (sample_blurry_receipt.png)...")
    blurry_receipt = extract_receipt_data(blurry_path)
    res_2 = audit_claim(blurry_receipt, submission_date=today)
    print_audit_result("TEST 2: Blurry Receipt Guardrail (Expected: NEEDS_CLARIFICATION)", res_2)

    # Test 3: Compliant Lunch Receipt
    compliant_receipt = ReceiptData(
        vendor="Green Bowl Cafe",
        date=(date.today() - timedelta(days=3)).isoformat(),
        items=[
            ReceiptItem(description="Chicken Power Bowl (Lunch)", amount=18.00, category="meal"),
            ReceiptItem(description="Iced Green Tea", amount=4.50, category="meal"),
        ],
        subtotal=22.50,
        tax=2.00,
        tip=3.50,
        total=28.00,
        currency="USD",
        is_blurry=False,
        confidence_score=1.0,
    )
    res_3 = audit_claim(compliant_receipt, submission_date=today)
    print_audit_result("TEST 3: Compliant Lunch Receipt (Expected: APPROVED)", res_3)

    # Test 4: Late Submission (> 30 days old)
    old_receipt = ReceiptData(
        vendor="Airport Bistro",
        date=(date.today() - timedelta(days=45)).isoformat(),
        items=[
            ReceiptItem(description="Turkey Sandwich (Lunch)", amount=16.00, category="meal"),
        ],
        subtotal=16.00,
        tax=1.50,
        tip=2.50,
        total=20.00,
        currency="USD",
        is_blurry=False,
        confidence_score=1.0,
    )
    res_4 = audit_claim(old_receipt, submission_date=today)
    print_audit_result("TEST 4: Late Submission > 30 Days (Expected: REJECTED)", res_4)

    # Sanity Assertions
    assert res_1.verdict == "PARTIAL", f"Expected PARTIAL, got {res_1.verdict}"
    assert res_2.verdict == "NEEDS_CLARIFICATION", f"Expected NEEDS_CLARIFICATION, got {res_2.verdict}"
    assert res_3.verdict == "APPROVED", f"Expected APPROVED, got {res_3.verdict}"
    assert res_4.verdict == "REJECTED", f"Expected REJECTED, got {res_4.verdict}"

    print("\n" + "=" * 70)
    print("  🎉 PHASE 5 VERIFICATION COMPLETE: All 4 Audit Scenarios Passed! 🎉")
    print("=" * 70)


if __name__ == "__main__":
    run_phase_5_tests()
