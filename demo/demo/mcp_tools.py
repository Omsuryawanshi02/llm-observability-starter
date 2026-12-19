
"""Local MCP-style tools for the Customer Support demo.

These endpoints simulate a separate tool service. The agent will call
them over HTTP so attendees can implement traceparent propagation.
"""
import uuid
from typing import Any

from fastapi import APIRouter, Request
from opentelemetry import trace
from opentelemetry.propagate import extract
from pydantic import BaseModel, Field

from .telemetry import MCP_CALLS_TOTAL, logger, redact_pii

router = APIRouter(prefix="/mcp/tools", tags=["MCP Tools"])
_tracer = trace.get_tracer("customer-support-mcp")


# -------------------------------------------------------------------
# Customer Support Knowledge Base
# -------------------------------------------------------------------

POLICIES = {
    "refund": {
        "title": "Refund Policy",
        "content": (
            "Customers can request a refund within 30 days of purchase. "
            "Refund requests must include the order ID. Approved refunds "
            "are returned to the original payment method within 5-7 business days."
        ),
    },
    "billing": {
        "title": "Billing Support SLA",
        "content": (
            "Billing queries receive an initial response within 24 business "
            "hours. Duplicate charges and failed payments are treated as "
            "high-priority billing incidents."
        ),
    },
    "escalation": {
        "title": "Ticket Escalation",
        "content": (
            "Customers can request escalation when an issue remains "
            "unresolved after the initial support response. Critical "
            "account access and payment issues should be marked urgent."
        ),
    },
}

PRICING = {
    "basic": {
        "name": "Basic",
        "monthly_price": 19,
        "currency": "USD",
        "features": ["1 user"],
    },
    "pro": {
        "name": "Pro",
        "monthly_price": 49,
        "currency": "USD",
        "features": ["5 users"],
    },
    "enterprise": {
        "name": "Enterprise",
        "monthly_price": None,
        "currency": "USD",
        "features": ["Custom pricing", "Dedicated support"],
    },
}

class PolicyRequest(BaseModel):
    topic: str = Field(min_length=1)


class PricingRequest(BaseModel):
    tier: str = Field(min_length=1)


class TicketRequest(BaseModel):
    customer_email: str
    issue: str = Field(min_length=1)
    priority: str = "normal"


_POLICY_KEYWORDS = {
    "refund": ("refund", "refunds", "return"),
    "billing": ("billing", "charge", "charged", "payment", "invoice"),
    "escalation": ("escalation", "escalate", "ticket", "urgent"),
}


@router.post("/lookup_policy")
async def lookup_policy(request: PolicyRequest, raw_request: Request) -> dict[str, Any]:
    """Look up a Customer Support policy."""
    ctx = extract(dict(raw_request.headers))
    with _tracer.start_as_current_span("mcp.tool.lookup_policy", context=ctx) as span:
        topic = request.topic.lower().strip()
        span.set_attribute("mcp.tool_name", "lookup_policy")
        span.set_attribute("mcp.topic", redact_pii(topic)[:120])

        for key, policy in POLICIES.items():
            keywords = _POLICY_KEYWORDS.get(key, (key,))
            if topic == key or any(kw in topic for kw in keywords):
                span.set_attribute("mcp.found", True)
                MCP_CALLS_TOTAL.add(1, {"tool_name": "lookup_policy", "status": "ok"})
                logger.info("MCP lookup_policy matched policy=%s", key)
                return {"found": True, **policy}

        span.set_attribute("mcp.found", False)
        MCP_CALLS_TOTAL.add(1, {"tool_name": "lookup_policy", "status": "miss"})
        logger.info("MCP lookup_policy miss")
        return {
            "found": False,
            "message": "No matching policy was found.",
        }


@router.post("/lookup_pricing")
async def lookup_pricing(request: PricingRequest, raw_request: Request) -> dict[str, Any]:
    """Look up a subscription plan."""
    ctx = extract(dict(raw_request.headers))
    with _tracer.start_as_current_span("mcp.tool.lookup_pricing", context=ctx) as span:
        tier = request.tier.lower().strip()
        span.set_attribute("mcp.tool_name", "lookup_pricing")
        span.set_attribute("mcp.tier", tier)
        pricing = PRICING.get(tier)

        if not pricing:
            span.set_attribute("mcp.found", False)
            MCP_CALLS_TOTAL.add(1, {"tool_name": "lookup_pricing", "status": "miss"})
            return {
                "found": False,
                "message": "Pricing tier not found.",
                "available_tiers": list(PRICING.keys()),
            }

        span.set_attribute("mcp.found", True)
        MCP_CALLS_TOTAL.add(1, {"tool_name": "lookup_pricing", "status": "ok"})
        logger.info("MCP lookup_pricing tier=%s", tier)
        return {"found": True, **pricing}


@router.post("/create_ticket")
async def create_ticket(request: TicketRequest, raw_request: Request) -> dict[str, Any]:
    """Create a simulated support ticket."""
    ctx = extract(dict(raw_request.headers))
    with _tracer.start_as_current_span("mcp.tool.create_ticket", context=ctx) as span:
        ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        span.set_attribute("mcp.tool_name", "create_ticket")
        span.set_attribute("mcp.ticket_id", ticket_id)
        span.set_attribute("mcp.priority", request.priority)
        MCP_CALLS_TOTAL.add(1, {"tool_name": "create_ticket", "status": "ok"})
        logger.info(
            "MCP create_ticket ticket_id=%s priority=%s customer=%s",
            ticket_id,
            request.priority,
            redact_pii(request.customer_email),
        )

        return {
            "created": True,
            "ticket_id": ticket_id,
            "customer_email": request.customer_email,
            "issue": request.issue,
            "priority": request.priority,
            "status": "open",
            "message": "Your support ticket has been created.",
        }
