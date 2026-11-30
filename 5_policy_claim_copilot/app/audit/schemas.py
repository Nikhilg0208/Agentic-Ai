"""
Pydantic Schemas for Claim Auditing Results
"""

from typing import List, Literal
from pydantic import BaseModel, Field


class LineItemAudit(BaseModel):
    description: str = Field(description="Description of the receipt line item or charge (e.g., item name, tax, or tip)")
    claimed_amount: float = Field(description="Amount claimed for this item")
    approved_amount: float = Field(description="Amount approved for reimbursement based on policy rules")
    status: Literal["APPROVED", "PARTIAL", "REJECTED"] = Field(
        description="Item-level audit decision"
    )
    reason: str = Field(description="Clear justification citing the relevant policy rule")


class ClaimAuditResult(BaseModel):
    verdict: Literal["APPROVED", "PARTIAL", "REJECTED", "NEEDS_CLARIFICATION"] = Field(
        description="Overall claim verdict"
    )
    total_claimed: float = Field(description="Total amount claimed on the receipt")
    total_approved: float = Field(description="Total amount approved for reimbursement")
    total_rejected: float = Field(description="Total amount rejected / non-reimbursable")
    item_audits: List[LineItemAudit] = Field(
        default_factory=list,
        description="Line-by-line audit breakdown of items (and tax/tip if applicable)"
    )
    policy_citations: List[str] = Field(
        default_factory=list,
        description="Specific policy sections or rules applied during auditing"
    )
    summary_explanation: str = Field(
        description="Clear, employee-friendly explanation of the final verdict and amounts"
    )
