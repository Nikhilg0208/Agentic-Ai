"""
Claim Auditing Engine
---------------------
Phase 5 Responsibility:
1. Validate receipt readability (flag blurry/incomplete receipts early).
2. Dynamically retrieve relevant policy rules from Qdrant based on receipt contents.
3. Compare extracted receipt items, dates, and totals against company policy rules.
4. Produce a structured ClaimAuditResult (APPROVED, PARTIAL, REJECTED, or NEEDS_CLARIFICATION).
"""

from datetime import date
from typing import List, Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from app.config import settings
from app.vision.schemas import ReceiptData
from app.rag.retriever import retrieve_relevant_clauses
from app.audit.schemas import ClaimAuditResult


AUDIT_PROMPT = """You are a strict, fair corporate Expense & Claim Auditor.
Your job is to audit an employee's expense receipt against the official company policy clauses below.

EVALUATION CONTEXT:
- Claim Submission / Evaluation Date: {submission_date}
- Additional Employee Context / Pre-approvals: {user_context}

EXTRACTED RECEIPT DATA (JSON):
{receipt_json}

RETRIEVED COMPANY POLICY CLAUSES:
{policy_context}

AUDITING RULES & INSTRUCTIONS:
1. **Submission Deadline:** Compare `receipt.date` against `{submission_date}`. If the receipt is older than the policy deadline (e.g., 30 days), the entire claim MUST be `REJECTED` (`total_approved = 0.0`, `total_rejected = total_claimed`).
2. **Itemized Receipt Rule:** Check whether the receipt satisfies itemized requirements if above the threshold.
3. **Line-Item Compliance:** Audit every item in `items` individually:
   - **Standard Business Travel Assumption:** Treat submitted receipts as eligible business travel expenses unless explicitly indicated otherwise. Standard meals (breakfast, lunch, dinner) do NOT require pre-approval.
   - **Non-Alcoholic Beverages:** Water, soda, tea, and coffee on a restaurant/meal receipt count as part of the meal expense, not personal items.
   - **Disallowed Items (Item-Level Only):** Reject alcohol (unless explicit VP pre-approval for client entertainment is stated in Additional Employee Context or receipt notes), personal items (toiletries, souvenirs, minibar snacks, pay-per-view), and luxury rides. **IMPORTANT:** Do NOT reject the entire receipt just because one item is disallowed! Only reject the specific disallowed item(s); still approve all eligible meal/food/non-alcoholic items (subject to caps) and set overall `verdict = "PARTIAL"`.
   - **Category Caps:** Enforce category spending caps (e.g., Breakfast max, Lunch max, Dinner max, Daily Total Cap). For a dinner receipt (e.g., evening time or dinner items), check eligible meal items against the Dinner cap ($60). If eligible items exceed the cap, approve up to the cap and mark as `PARTIAL`.
4. **Tax & Tip Handling:** Account for `tax` and `tip` transparently so the numbers reconcile cleanly:
   - `total_claimed` should match `receipt.total` (or sum of items + tax + tip if total is missing).
   - If some items are rejected (e.g., alcohol), treat tax/tip proportionally or explain explicitly in `item_audits` and `summary_explanation` so that `round(total_approved + total_rejected, 2) == round(total_claimed, 2)`.
5. **Overall Verdict:**
   - `APPROVED`: 100% of `total_claimed` is approved.
   - `PARTIAL`: Some amount > 0 is approved and some amount > 0 is rejected.
   - `REJECTED`: `total_approved == 0.0`.
6. **Citations:** List every policy section title/rule applied in `policy_citations`, and write a concise, helpful `summary_explanation`.
"""


def fetch_relevant_policy_rules(receipt: ReceiptData, top_k_per_query: int = 2) -> List[str]:
    """
    Generates targeted semantic search queries from the receipt's items and metadata,
    retrieves matching policy clauses from Qdrant, and deduplicates them.
    """
    queries = [
        "itemized receipt requirement and submission deadline",
        "meal reimbursement daily maximum allowance breakfast lunch dinner",
    ]

    categories = {
        (item.category or "other").lower()
        for item in receipt.items
    }

    category_query_map = {
        "alcohol": "alcohol wine beer reimbursement rules client entertainment",
        "lodging": "hotel lodging accommodation nightly rate limit",
        "transportation": "flights taxi uber rental car transportation rules",
        "other": "personal expenses non-reimbursable items",
    }

    for cat in sorted(categories):
        if cat in category_query_map:
            queries.append(category_query_map[cat])

    if receipt.vendor:
        queries.append(f"expense policy rules for {receipt.vendor}")

    seen_contents = set()
    unique_clauses: List[str] = []

    for q in queries:
        results = retrieve_relevant_clauses(query=q, top_k=top_k_per_query)
        for res in results:
            content = res["content"]
            if content not in seen_contents:
                seen_contents.add(content)
                unique_clauses.append(content)

    return unique_clauses


def audit_claim(
    receipt: ReceiptData,
    submission_date: Optional[str] = None,
    user_context: Optional[str] = None,
    model_name: str = "gpt-4o-mini",
) -> ClaimAuditResult:
    """
    Audits a structured ReceiptData object against indexed policy rules in Qdrant.
    """
    claimed_total = float(receipt.total or 0.0)

    # 1. Early Quality Guardrail: never audit blurry or unreadable receipts
    if receipt.is_blurry or receipt.confidence_score < 0.6 or receipt.total is None:
        reason = receipt.notes or "The receipt image is blurry, incomplete, or missing the total amount."
        return ClaimAuditResult(
            verdict="NEEDS_CLARIFICATION",
            total_claimed=claimed_total,
            total_approved=0.0,
            total_rejected=0.0,
            item_audits=[],
            policy_citations=[],
            summary_explanation=(
                f"Cannot audit this claim yet: {reason} "
                "Please upload a clearer, complete photo of the itemized receipt."
            ),
        )

    # 2. Retrieve relevant policy rules from Qdrant
    policy_clauses = fetch_relevant_policy_rules(receipt)
    if not policy_clauses:
        return ClaimAuditResult(
            verdict="NEEDS_CLARIFICATION",
            total_claimed=claimed_total,
            total_approved=0.0,
            total_rejected=0.0,
            item_audits=[],
            policy_citations=[],
            summary_explanation=(
                "No company policy clauses were found in the knowledge base. "
                "Please index a policy document before auditing claims."
            ),
        )

    policy_context = "\n\n---\n\n".join(policy_clauses)
    eval_date = submission_date or date.today().isoformat()
    context_note = user_context or "None provided."

    # 3. Run Structured LLM Audit
    prompt = ChatPromptTemplate.from_template(AUDIT_PROMPT)
    llm = ChatOpenAI(
        model=model_name,
        temperature=0.0,
        api_key=settings.OPENAI_API_KEY,
    ).with_structured_output(ClaimAuditResult)

    chain = prompt | llm
    result: ClaimAuditResult = chain.invoke({
        "submission_date": eval_date,
        "user_context": context_note,
        "receipt_json": receipt.model_dump_json(indent=2),
        "policy_context": policy_context,
    })

    return result
