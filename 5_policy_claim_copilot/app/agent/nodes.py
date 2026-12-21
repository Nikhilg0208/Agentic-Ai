"""
LangGraph Agent Nodes
---------------------
Each node wraps an existing domain module (Vision, RAG, Audit) and updates AgentState.
"""

import json
import os
from typing import Any, Dict, List, Literal
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

from app.config import settings
from app.agent.state import AgentState
from app.vision.extractor import extract_receipt_data
from app.vision.schemas import ReceiptData
from app.rag.qa_chain import answer_policy_question
from app.audit.auditor import audit_claim, fetch_relevant_policy_rules
from app.audit.schemas import ClaimAuditResult


class RouteDecision(BaseModel):
    """Structured routing decision for text-only turns when prior claim state exists."""

    route: Literal["follow_up", "rag_qa"] = Field(
        description=(
            "Choose 'follow_up' if the user is asking about the previously uploaded/audited "
            "receipt or claim verdict (e.g. 'Why was item 2 rejected?', 'What was the total?'). "
            "Choose 'rag_qa' if the user is asking a brand-new general company policy question."
        )
    )


def _get_latest_user_text(messages: List[BaseMessage]) -> str:
    """Extracts the text content of the most recent HumanMessage in the conversation."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            if isinstance(msg.content, str):
                return msg.content.strip()
            return str(msg.content)
    return ""


def _get_chat_model(model_name: str = "gpt-4o-mini") -> ChatOpenAI:
    """Returns a deterministic ChatOpenAI client configured from app settings."""
    return ChatOpenAI(
        model=model_name,
        temperature=0.0,
        api_key=settings.OPENAI_API_KEY,
    )


def _format_audit_reply(result: ClaimAuditResult) -> str:
    """Formats a ClaimAuditResult into a clear, readable assistant response."""
    lines = [
        f"**Claim Verdict: {result.verdict}**",
        (
            f"- Total Claimed: ${result.total_claimed:.2f} | "
            f"Approved: ${result.total_approved:.2f} | "
            f"Rejected: ${result.total_rejected:.2f}"
        ),
    ]

    if result.item_audits:
        lines.append("\n**Line-Item Breakdown:**")
        for item in result.item_audits:
            lines.append(
                f"- [{item.status}] {item.description} "
                f"(Claimed ${item.claimed_amount:.2f}, Approved ${item.approved_amount:.2f}): "
                f"{item.reason}"
            )

    if result.policy_citations:
        lines.append("\n**Policy Citations:**")
        for citation in result.policy_citations:
            lines.append(f"- {citation}")

    lines.append(f"\n**Summary:** {result.summary_explanation}")
    return "\n".join(lines)


def router_node(state: AgentState) -> Dict[str, Any]:
    """
    Inspects the current input and persisted state to choose the next branch:
    - 'vision': when a new receipt image is attached.
    - 'follow_up': when the user asks a follow-up about an existing receipt/audit.
    - 'rag_qa': when the user asks a general company policy question.
    """
    image_path = (state.get("image_path") or "").strip()
    if image_path:
        return {"route": "vision", "needs_clarification": False}

    has_prior_claim = bool(state.get("extracted_receipt") or state.get("audit_result"))
    if not has_prior_claim:
        return {"route": "rag_qa"}

    latest_text = _get_latest_user_text(state.get("messages", []))
    if not latest_text:
        return {"route": "follow_up"}

    classifier_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Classify whether the user's latest message is a 'follow_up' about the "
            "previously submitted receipt/audit, or a general 'rag_qa' policy question.",
        ),
        (
            "human",
            "Previous receipt vendor: {vendor}\nPrevious verdict: {verdict}\nLatest message: {question}",
        ),
    ])
    receipt_data = state.get("extracted_receipt") or {}
    decision: RouteDecision = (
        classifier_prompt | _get_chat_model().with_structured_output(RouteDecision)
    ).invoke({
        "vendor": receipt_data.get("vendor") or "Unknown",
        "verdict": state.get("verdict") or "None",
        "question": latest_text,
    })
    return {"route": decision.route}


def vision_node(state: AgentState) -> Dict[str, Any]:
    """
    Extracts structured receipt data from the attached image and checks readability.
    Clears `image_path` afterward so subsequent text-only turns do not re-run vision.
    """
    image_path = (state.get("image_path") or "").strip()
    if not image_path or not os.path.exists(image_path):
        fallback_receipt = ReceiptData(
            is_blurry=True,
            confidence_score=0.0,
            notes=f"Receipt image file could not be found at '{image_path}'.",
        )
        return {
            "extracted_receipt": fallback_receipt.model_dump(),
            "needs_clarification": True,
            "image_path": None,
        }

    receipt = extract_receipt_data(image_path)
    needs_clarification = bool(
        receipt.is_blurry or receipt.confidence_score < 0.6 or receipt.total is None
    )

    return {
        "extracted_receipt": receipt.model_dump(),
        "needs_clarification": needs_clarification,
        "image_path": None,
    }


def clarify_node(state: AgentState) -> Dict[str, Any]:
    """Asks the user to upload a clearer receipt photo when extraction quality is low."""
    receipt_dict = state.get("extracted_receipt") or {}
    reason = receipt_dict.get("notes") or (
        "The receipt image appears blurry, incomplete, or is missing the total amount."
    )
    reply = (
        f"I couldn't audit this receipt yet: {reason}\n"
        "Please upload a clearer, complete photo of the itemized receipt so I can check it against company policy."
    )
    return {
        "verdict": "NEEDS_CLARIFICATION",
        "final_response": reply,
        "messages": [AIMessage(content=reply)],
    }


def rag_node(state: AgentState) -> Dict[str, Any]:
    """Retrieves relevant policy clauses from Qdrant for the extracted receipt."""
    receipt_dict = state.get("extracted_receipt")
    if not receipt_dict:
        return {"policy_clauses": []}

    receipt = ReceiptData(**receipt_dict)
    clauses = fetch_relevant_policy_rules(receipt)
    return {"policy_clauses": clauses}


def auditor_node(state: AgentState) -> Dict[str, Any]:
    """Audits the extracted receipt against policy rules and saves the structured verdict."""
    receipt = ReceiptData(**state["extracted_receipt"])
    latest_text = _get_latest_user_text(state.get("messages", []))
    user_context = state.get("user_context") or latest_text or None

    result = audit_claim(
        receipt=receipt,
        submission_date=state.get("submission_date"),
        user_context=user_context,
    )
    reply = _format_audit_reply(result)

    return {
        "audit_result": result.model_dump(),
        "verdict": result.verdict,
        "final_response": reply,
        "messages": [AIMessage(content=reply)],
    }


def rag_qa_node(state: AgentState) -> Dict[str, Any]:
    """Answers a general text-only policy question using the RAG Q&A chain."""
    question = _get_latest_user_text(state.get("messages", []))
    if not question:
        reply = "Please provide a policy question or upload a receipt image to check."
        return {
            "final_response": reply,
            "messages": [AIMessage(content=reply)],
        }

    qa_result = answer_policy_question(question=question, top_k=3)
    answer = qa_result["answer"]
    cited_texts = [clause["content"] for clause in qa_result.get("cited_clauses", [])]

    return {
        "policy_clauses": cited_texts,
        "final_response": answer,
        "messages": [AIMessage(content=answer)],
    }


def responder_node(state: AgentState) -> Dict[str, Any]:
    """Answers follow-up questions using persisted receipt, audit verdict, policy clauses, and chat history."""
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are the Policy & Claim Copilot. Answer the employee's follow-up question "
            "accurately using ONLY the saved receipt details, audit verdict, retrieved policy clauses, "
            "and conversation history below.\n\n"
            "SAVED RECEIPT DATA:\n{receipt_json}\n\n"
            "SAVED AUDIT RESULT:\n{audit_json}\n\n"
            "RELEVANT POLICY CLAUSES:\n{policy_context}",
        ),
        MessagesPlaceholder(variable_name="history"),
    ])

    policy_clauses = state.get("policy_clauses") or []
    policy_context = "\n\n---\n\n".join(policy_clauses) if policy_clauses else "None saved."

    chain = prompt | _get_chat_model() | StrOutputParser()
    reply = chain.invoke({
        "receipt_json": json.dumps(state.get("extracted_receipt") or {}, indent=2),
        "audit_json": json.dumps(state.get("audit_result") or {}, indent=2),
        "policy_context": policy_context,
        "history": state.get("messages", []),
    }).strip()

    return {
        "final_response": reply,
        "messages": [AIMessage(content=reply)],
    }
