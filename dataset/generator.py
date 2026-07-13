"""
Realistic email-response dataset generator.

Produces ~1000 balanced business email / reply pairs across 20 categories
with varied length, tone, urgency, difficulty, and writing style.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import string
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

# Allow running as script from project root or dataset/
try:
    from config import PROJECT_ROOT, get_settings
    from logging_utils import setup_logging
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from config import PROJECT_ROOT, get_settings
    from logging_utils import setup_logging

logger = setup_logging("dataset.generator")

CATEGORIES: list[str] = [
    "customer_support",
    "refund_requests",
    "sales_inquiries",
    "meeting_scheduling",
    "technical_support",
    "hr_communication",
    "recruitment",
    "vendor_communication",
    "internal_updates",
    "project_management",
    "it_requests",
    "security_alerts",
    "finance",
    "leave_requests",
    "product_feedback",
    "feature_requests",
    "account_cancellation",
    "subscription_renewal",
    "password_reset",
    "legal_requests",
]

FIRST_NAMES = [
    "Alex", "Jordan", "Sam", "Taylor", "Morgan", "Casey", "Riley", "Avery",
    "Quinn", "Blake", "Jamie", "Cameron", "Drew", "Harper", "Reese", "Parker",
    "Priya", "Omar", "Sofia", "Liam", "Maya", "Noah", "Anika", "Ethan",
    "Zara", "Kai", "Nina", "Leo", "Aisha", "Marcus", "Elena", "Diego",
]

LAST_NAMES = [
    "Chen", "Patel", "Nguyen", "Garcia", "Kim", "Singh", "Brown", "Wilson",
    "Martinez", "Anderson", "Lee", "Lopez", "Harris", "Clark", "Lewis",
    "Walker", "Young", "Allen", "King", "Wright", "Scott", "Torres", "Ng",
]

COMPANIES = [
    "Nimbus Analytics", "BrightPath Soft", "Harbor Retail", "Vertex Labs",
    "Northwind Foods", "Cedar Health", "Orbit Media", "Summit Finance",
    "BluePeak Logistics", "Aether Cloud", "Lumen Devices", "Forge Tools",
]

DOMAINS = [
    "nimbus.io", "brightpath.com", "harbor.co", "vertexlabs.ai",
    "northwind.food", "cedar.health", "orbit.media", "summit.fin",
    "bluepeak.log", "aether.cloud", "lumen.dev", "forgetools.com",
]

RESPONSE_STYLES = [
    "formal",
    "friendly",
    "empathetic",
    "concise",
    "detailed",
    "apologetic",
    "assertive",
]

URGENCY_LEVELS = ["low", "medium", "high", "critical"]
SENTIMENTS = ["positive", "neutral", "negative", "frustrated", "grateful"]
DIFFICULTIES = ["easy", "medium", "hard", "ambiguous"]


@dataclass
class EmailRecord:
    """Single email / response pair."""

    email_id: str
    thread_id: str
    sender: str
    receiver: str
    subject: str
    body: str
    intent: str
    urgency: str
    sentiment: str
    department: str
    difficulty: str
    response: str
    response_style: str
    category: str


def _person(rng: random.Random) -> tuple[str, str]:
    first = rng.choice(FIRST_NAMES)
    last = rng.choice(LAST_NAMES)
    domain = rng.choice(DOMAINS)
    email = f"{first.lower()}.{last.lower()}@{domain}"
    return f"{first} {last}", email


def _id(prefix: str, idx: int) -> str:
    return f"{prefix}_{idx:04d}"


def _pick_style(rng: random.Random, sentiment: str) -> str:
    if sentiment in {"frustrated", "negative"}:
        return rng.choice(["empathetic", "apologetic", "formal"])
    if sentiment == "grateful":
        return rng.choice(["friendly", "formal"])
    return rng.choice(RESPONSE_STYLES)


# ---------------------------------------------------------------------------
# Category templates: each returns (subject, body, intent, urgency, sentiment,
# difficulty, response, response_style)
# ---------------------------------------------------------------------------


def _tpl_customer_support(rng: random.Random) -> dict[str, str]:
    order = rng.randint(10000, 99999)
    product = rng.choice(["Pro Plan", "Starter Kit", "Analytics Dashboard", "Mobile App"])
    issues = [
        (
            f"My {product} order #{order} never arrived",
            f"Hi,\n\nI placed order #{order} for the {product} two weeks ago and tracking still says "
            f"'label created'. This is unacceptable. I need this for a client demo on Friday.\n\n"
            f"Please escalate.\n\nThanks",
            "track_missing_shipment",
            "high",
            "frustrated",
            "medium",
            f"Hi,\n\nI'm sorry your order #{order} for the {product} has not arrived. I've escalated "
            f"this to our shipping team and initiated a replacement with expedited delivery. "
            f"You'll receive a new tracking number within 24 hours. Please reply if the demo date "
            f"changes so we can prioritize accordingly.\n\nBest regards",
        ),
        (
            f"Can't access {product} after payment",
            f"Hello support,\n\nI paid for {product} yesterday (confirmation #{order}) but my account "
            f"still shows the free tier. I tried logging out/in and clearing cache.\n\n"
            f"Can you activate it?\n\nRegards",
            "activate_paid_access",
            "medium",
            "neutral",
            "easy",
            f"Hello,\n\nThank you for reaching out. I've confirmed payment #{order} and activated "
            f"{product} on your account. Please refresh or sign out and back in. If the free-tier "
            f"badge persists after 10 minutes, reply with a screenshot and I'll investigate further.\n\n"
            f"Best regards",
        ),
        (
            "Wrong item delivered",
            f"Team,\n\nOrder #{order} arrived but it was the wrong SKU. I ordered {product} and received "
            f"something else entirely. Packaging was intact so this looks like a warehouse mix-up.\n\n"
            f"What are my options?",
            "resolve_wrong_item",
            "medium",
            "negative",
            "medium",
            f"Hi,\n\nI'm sorry you received the wrong item for order #{order}. You can either keep the "
            f"delivered item with a partial refund or request a prepaid return label and a correct "
            f"{product} shipment. Reply with your preference and a photo of the packing slip if available.\n\n"
            f"Apologies for the inconvenience.",
        ),
    ]
    subject, body, intent, urgency, sentiment, difficulty, response = rng.choice(issues)
    return {
        "subject": subject,
        "body": body,
        "intent": intent,
        "urgency": urgency,
        "sentiment": sentiment,
        "difficulty": difficulty,
        "response": response,
        "response_style": _pick_style(rng, sentiment),
        "department": "Customer Support",
    }


def _tpl_refund_requests(rng: random.Random) -> dict[str, str]:
    amount = rng.choice([29.99, 49.0, 99.0, 199.0, 499.0])
    order = rng.randint(20000, 89999)
    reason = rng.choice(
        ["duplicate charge", "service unused", "product defective", "accidental purchase"]
    )
    angry = rng.random() < 0.35
    if angry:
        body = (
            f"I want a FULL refund of ${amount:.2f} for order #{order}. Reason: {reason}.\n\n"
            f"I've already emailed three times with no useful reply. If this isn't resolved in 48 hours "
            f"I'm disputing the charge with my bank.\n\nDo not send me another FAQ link."
        )
        sentiment, urgency, difficulty = "frustrated", "high", "hard"
        response = (
            f"I'm sorry for the delayed response and the frustration around order #{order}. "
            f"I've approved a full refund of ${amount:.2f} for {reason}. Funds typically appear "
            f"in 5–7 business days depending on your bank. I've also noted your case so you won't "
            f"receive automated FAQ replies for this thread. Reply if the refund hasn't posted after 7 days."
        )
    else:
        body = (
            f"Hi,\n\nCould I request a refund of ${amount:.2f} for order #{order}? "
            f"The reason is {reason}. Happy to provide any documents you need.\n\nThanks"
        )
        sentiment, urgency, difficulty = "neutral", "medium", "easy"
        response = (
            f"Hi,\n\nI've processed a refund of ${amount:.2f} for order #{order} ({reason}). "
            f"Please allow 5–7 business days for the amount to appear. Let me know if you need a "
            f"written confirmation for your records.\n\nBest regards"
        )
    return {
        "subject": f"Refund request for order #{order}",
        "body": body,
        "intent": "request_refund",
        "urgency": urgency,
        "sentiment": sentiment,
        "difficulty": difficulty,
        "response": response,
        "response_style": _pick_style(rng, sentiment),
        "department": "Billing",
    }


def _tpl_sales_inquiries(rng: random.Random) -> dict[str, str]:
    seats = rng.choice([10, 25, 50, 100, 250])
    company = rng.choice(COMPANIES)
    body = (
        f"Hello,\n\nWe're evaluating your platform for {company}. We need roughly {seats} seats, "
        f"SSO (SAML), and a data residency option in the EU.\n\n"
        f"Could you share pricing, implementation timeline, and whether you offer a pilot?\n\n"
        f"Also — do you integrate with Salesforce and Slack?\n\nBest"
    )
    response = (
        f"Hello,\n\nThank you for considering us for {company}. For ~{seats} seats with SAML SSO "
        f"and EU data residency, I recommend our Business plan. Typical implementation is 2–4 weeks. "
        f"We do offer a 30-day pilot, and we support Salesforce and Slack out of the box.\n\n"
        f"I can send a tailored quote and a short discovery call invite — what times work this week?\n\n"
        f"Best regards"
    )
    return {
        "subject": f"Enterprise pricing inquiry — {company}",
        "body": body,
        "intent": "request_sales_quote",
        "urgency": rng.choice(["low", "medium"]),
        "sentiment": "positive",
        "difficulty": "medium",
        "response": response,
        "response_style": "formal",
        "department": "Sales",
    }


def _tpl_meeting_scheduling(rng: random.Random) -> dict[str, str]:
    topic = rng.choice(
        ["Q3 roadmap review", "onboarding kickoff", "contract negotiation", "demo follow-up"]
    )
    ambiguous = rng.random() < 0.3
    if ambiguous:
        body = (
            f"Can we meet sometime next week about {topic}? I'm mostly free except Tue morning. "
            f"Maybe 30 min? Or longer if needed. Your timezone?"
        )
        difficulty = "ambiguous"
        response = (
            f"Happy to meet about {topic}. To lock a time, could you confirm: (1) preferred length "
            f"(30 vs 60 min), (2) your timezone, and (3) two or three windows outside Tuesday morning? "
            f"I'll send a calendar invite once we align."
        )
    else:
        body = (
            f"Hi,\n\nAre you available Thursday 2:00–3:00 PM IST for a {topic} call? "
            f"If not, Friday 10:00 AM IST also works.\n\nThanks"
        )
        difficulty = "easy"
        response = (
            f"Thursday 2:00–3:00 PM IST works for me for the {topic} call. I'll send a calendar invite "
            f"with a video link shortly. Looking forward to it."
        )
    return {
        "subject": f"Schedule: {topic}",
        "body": body,
        "intent": "schedule_meeting",
        "urgency": "medium",
        "sentiment": "neutral",
        "difficulty": difficulty,
        "response": response,
        "response_style": "concise",
        "department": "Operations",
    }


def _tpl_technical_support(rng: random.Random) -> dict[str, str]:
    error = rng.choice(
        ["HTTP 502 on /api/v2/reports", "WebSocket disconnect after 30s", "CSV export truncates rows"]
    )
    long_form = rng.random() < 0.4
    env = rng.choice(["production", "staging"])
    if long_form:
        body = (
            f"We're seeing {error} in {env}.\n\n"
            f"Steps to reproduce:\n"
            f"1. Authenticate with a service account\n"
            f"2. Call the endpoint with a date range > 90 days\n"
            f"3. Failure occurs within ~2 seconds\n\n"
            f"Started after yesterday's deploy. Request IDs: req_{rng.randint(1000,9999)}, "
            f"req_{rng.randint(1000,9999)}. Impact: reporting blocked for finance.\n\n"
            f"Any hotfix ETA?"
        )
        difficulty = "hard"
        urgency = "high"
    else:
        body = f"Getting {error} in {env}. Started today. Need help ASAP."
        difficulty = "medium"
        urgency = "high"
    response = (
        f"Thanks for the detailed report on {error} in {env}. We've reproduced the issue on our side "
        f"and opened an incident. A fix is in progress; I'll share an ETA within 2 hours and a status "
        f"update when the hotfix lands. In the meantime, narrowing the date range to ≤90 days should "
        f"avoid the failure path if that works for your team."
    )
    return {
        "subject": f"Bug: {error}",
        "body": body,
        "intent": "report_technical_issue",
        "urgency": urgency,
        "sentiment": "frustrated" if long_form else "neutral",
        "difficulty": difficulty,
        "response": response,
        "response_style": "detailed",
        "department": "Engineering Support",
    }


def _tpl_hr_communication(rng: random.Random) -> dict[str, str]:
    topics = [
        (
            "Benefits enrollment clarification",
            "Could you clarify the deadline for open enrollment and whether dependents need separate forms?",
            "clarify_benefits",
            "Open enrollment closes on the 25th. Dependents require a separate dependent information form "
            "in the HR portal under Benefits → Dependents. Reply if you need a walkthrough.",
        ),
        (
            "Remote work policy question",
            "Is hybrid still 3 days in office, or has that changed for my team?",
            "clarify_policy",
            "The company hybrid policy remains 3 days in office unless your manager has an approved "
            "exception on file. I can check your team's arrangement if you share your manager's name.",
        ),
    ]
    subject, body_q, intent, response = rng.choice(topics)
    return {
        "subject": subject,
        "body": f"Hi HR,\n\n{body_q}\n\nThanks",
        "intent": intent,
        "urgency": "low",
        "sentiment": "neutral",
        "difficulty": "easy",
        "response": f"Hi,\n\n{response}\n\nBest regards,\nHR Team",
        "response_style": "formal",
        "department": "HR",
    }


def _tpl_recruitment(rng: random.Random) -> dict[str, str]:
    role = rng.choice(["Backend Engineer", "ML Engineer", "Product Manager", "Data Analyst"])
    body = (
        f"Hi,\n\nI'm following up on my application for {role} (applied last week). "
        f"Could you share where things stand and typical timeline to first interview?\n\nThanks"
    )
    response = (
        f"Hi,\n\nThank you for your interest in the {role} role. Your application is under review. "
        f"We typically schedule first interviews within 1–2 weeks of application. We'll contact you "
        f"with next steps either way. Appreciate your patience.\n\nBest regards,\nTalent Team"
    )
    return {
        "subject": f"Application status — {role}",
        "body": body,
        "intent": "check_application_status",
        "urgency": "low",
        "sentiment": "neutral",
        "difficulty": "easy",
        "response": response,
        "response_style": "friendly",
        "department": "Recruiting",
    }


def _tpl_vendor_communication(rng: random.Random) -> dict[str, str]:
    po = rng.randint(4000, 9999)
    body = (
        f"Please confirm delivery for PO-{po}. Our warehouse window is Tue–Thu 9am–3pm. "
        f"Also send the latest invoice PDF to ap@company.com."
    )
    response = (
        f"Confirmed: PO-{po} is scheduled for Wednesday within your 9am–3pm window. "
        f"Invoice PDF will be sent to ap@company.com today. Reply if you need a different delivery day."
    )
    return {
        "subject": f"PO-{po} delivery confirmation",
        "body": body,
        "intent": "confirm_vendor_delivery",
        "urgency": "medium",
        "sentiment": "neutral",
        "difficulty": "easy",
        "response": response,
        "response_style": "concise",
        "department": "Procurement",
    }


def _tpl_internal_updates(rng: random.Random) -> dict[str, str]:
    body = (
        "Can you send a short note to the org about the office Wi-Fi maintenance this Saturday "
        "6–10 AM? Mention VPN will still work."
    )
    response = (
        "Draft for all-hands:\n\nSubject: Office Wi-Fi maintenance — Saturday 6–10 AM\n\n"
        "We'll perform scheduled Wi-Fi maintenance this Saturday from 6:00–10:00 AM. On-site wireless "
        "may be unavailable during this window. VPN access will remain available. Thanks for planning ahead."
    )
    return {
        "subject": "Draft: Wi-Fi maintenance announcement",
        "body": body,
        "intent": "draft_internal_announcement",
        "urgency": "low",
        "sentiment": "neutral",
        "difficulty": "easy",
        "response": response,
        "response_style": "formal",
        "department": "Internal Comms",
    }


def _tpl_project_management(rng: random.Random) -> dict[str, str]:
    project = rng.choice(["Atlas Migration", "Checkout Redesign", "Data Pipeline v3"])
    body = (
        f"Status update needed for {project}: blockers, % complete, and whether we still hit the "
        f"end-of-month milestone. Stakeholders are asking."
    )
    response = (
        f"{project} status: ~70% complete. Current blocker is pending API credentials from the vendor "
        f"(ETA Thursday). End-of-month milestone remains achievable if credentials arrive by Thursday; "
        f"otherwise we'll propose a 3-day slip. I'll send a written update after standup tomorrow."
    )
    return {
        "subject": f"Status: {project}",
        "body": body,
        "intent": "provide_project_status",
        "urgency": "medium",
        "sentiment": "neutral",
        "difficulty": "medium",
        "response": response,
        "response_style": "detailed",
        "department": "PMO",
    }


def _tpl_it_requests(rng: random.Random) -> dict[str, str]:
    item = rng.choice(["laptop charger", "monitor", "software license for Figma", "VPN access"])
    body = f"Hi IT,\n\nI need a new {item}. Ticket urgency: work is blocked.\n\nThanks"
    response = (
        f"Hi,\n\nI've logged your request for a {item}. Expected fulfillment is 1–2 business days. "
        f"If this is fully blocking critical work, reply and we'll mark it P1 for same-day handling "
        f"where stock allows.\n\nIT Support"
    )
    return {
        "subject": f"Request: {item}",
        "body": body,
        "intent": "request_it_asset",
        "urgency": "high",
        "sentiment": "neutral",
        "difficulty": "easy",
        "response": response,
        "response_style": "concise",
        "department": "IT",
    }


def _tpl_security_alerts(rng: random.Random) -> dict[str, str]:
    body = (
        "We got an alert about a suspicious login from a new country on my account. "
        "I didn't authorize it. What should I do right now?"
    )
    response = (
        "Please take these steps immediately: (1) reset your password from a trusted device, "
        "(2) enable MFA if not already on, (3) revoke active sessions in Security Settings, "
        "(4) do not click links in unsolicited emails. I've flagged your account for monitoring. "
        "Reply with the approximate time of the alert if you have it."
    )
    return {
        "subject": "Suspicious login alert — need guidance",
        "body": body,
        "intent": "respond_security_incident",
        "urgency": "critical",
        "sentiment": "frustrated",
        "difficulty": "medium",
        "response": response,
        "response_style": "assertive",
        "department": "Security",
    }


def _tpl_finance(rng: random.Random) -> dict[str, str]:
    invoice = rng.randint(1000, 9999)
    body = (
        f"Please review invoice INV-{invoice}. The tax line looks incorrect for an interstate sale. "
        f"Can accounting confirm and reissue if needed?"
    )
    response = (
        f"Thanks for flagging INV-{invoice}. Accounting will recheck the interstate tax treatment and "
        f"reissue a corrected invoice if an adjustment is required. You'll receive an update within "
        f"2 business days."
    )
    return {
        "subject": f"Invoice INV-{invoice} tax question",
        "body": body,
        "intent": "review_invoice",
        "urgency": "medium",
        "sentiment": "neutral",
        "difficulty": "medium",
        "response": response,
        "response_style": "formal",
        "department": "Finance",
    }


def _tpl_leave_requests(rng: random.Random) -> dict[str, str]:
    days = rng.randint(2, 10)
    body = (
        f"I'd like to request {days} days of PTO starting next Monday. Coverage plan: handoff notes "
        f"will be in the shared drive and I'll be reachable for P0 only."
    )
    response = (
        f"Your PTO request for {days} days starting next Monday is approved, contingent on the handoff "
        f"notes being posted by Friday EOD. Enjoy your time off; we'll escalate only true P0s."
    )
    return {
        "subject": f"PTO request — {days} days",
        "body": body,
        "intent": "request_leave",
        "urgency": "low",
        "sentiment": "positive",
        "difficulty": "easy",
        "response": response,
        "response_style": "friendly",
        "department": "HR",
    }


def _tpl_product_feedback(rng: random.Random) -> dict[str, str]:
    product = rng.choice(["dashboard filters", "mobile notifications", "export flow"])
    tone = rng.choice(["grateful", "frustrated", "positive"])
    if tone == "frustrated":
        body = (
            f"The {product} experience is painful. It takes too many clicks and we lose context. "
            f"Please tell product this is costing us time every day."
        )
        response = (
            f"Thank you for the candid feedback on {product}. I've shared this with the product team "
            f"and tagged it as high-friction UX. We can't commit to a release date here, but I'll follow "
            f"up when there's a concrete improvement planned. Anything else that would help short-term?"
        )
    else:
        body = f"Loving the new {product} update — the empty states are much clearer. One nit: dark mode contrast."
        response = (
            f"Glad the {product} update is helping. I've logged the dark-mode contrast note for the design "
            f"team. Thanks for taking the time to share specifics."
        )
    return {
        "subject": f"Feedback: {product}",
        "body": body,
        "intent": "submit_product_feedback",
        "urgency": "low",
        "sentiment": tone,
        "difficulty": "easy",
        "response": response,
        "response_style": "empathetic" if tone == "frustrated" else "friendly",
        "department": "Product",
    }


def _tpl_feature_requests(rng: random.Random) -> dict[str, str]:
    feature = rng.choice(
        ["bulk edit for tags", "CSV scheduled exports", "role-based dashboard views"]
    )
    body = (
        f"Feature request: {feature}. Our team of 40 would use this weekly. "
        f"Is this on the roadmap? Any workaround today?"
    )
    response = (
        f"Thanks for requesting {feature}. It isn't shipping in the current quarter, but I've added "
        f"your use case to the roadmap ticket. A temporary workaround is exporting via API and applying "
        f"changes offline — I can share a short guide if helpful."
    )
    return {
        "subject": f"Feature request: {feature}",
        "body": body,
        "intent": "request_feature",
        "urgency": "low",
        "sentiment": "positive",
        "difficulty": "medium",
        "response": response,
        "response_style": "formal",
        "department": "Product",
    }


def _tpl_account_cancellation(rng: random.Random) -> dict[str, str]:
    reason = rng.choice(["switching vendors", "budget cuts", "low usage"])
    body = (
        f"Please cancel my account effective end of month. Reason: {reason}. "
        f"Confirm data export steps and whether prorated refunds apply."
    )
    response = (
        f"I'm sorry to see you go. I've scheduled cancellation for end of month due to {reason}. "
        f"You can export data from Settings → Data Export before the cancellation date. "
        f"Prorated refunds depend on your plan terms; Billing will confirm within 2 business days. "
        f"If there's anything we could improve, I'm happy to listen."
    )
    return {
        "subject": "Account cancellation request",
        "body": body,
        "intent": "cancel_account",
        "urgency": "medium",
        "sentiment": "neutral",
        "difficulty": "medium",
        "response": response,
        "response_style": "empathetic",
        "department": "Customer Success",
    }


def _tpl_subscription_renewal(rng: random.Random) -> dict[str, str]:
    plan = rng.choice(["Pro", "Business", "Enterprise"])
    body = (
        f"Our {plan} subscription renews soon. Can we get a renewal quote and confirm if last year's "
        f"discount still applies? Also update the billing contact to finance@company.com."
    )
    response = (
        f"Happy to help with your {plan} renewal. I'll send a renewal quote today and verify whether "
        f"prior discounts carry over. I've also updated the billing contact to finance@company.com. "
        f"Expect the quote within one business day."
    )
    return {
        "subject": f"{plan} subscription renewal",
        "body": body,
        "intent": "renew_subscription",
        "urgency": "medium",
        "sentiment": "neutral",
        "difficulty": "easy",
        "response": response,
        "response_style": "formal",
        "department": "Billing",
    }


def _tpl_password_reset(rng: random.Random) -> dict[str, str]:
    body = (
        "I can't reset my password — the reset email never arrives (checked spam). "
        "I need access before a client call in 2 hours."
    )
    response = (
        "Sorry you're blocked before your call. Please try: (1) whitelist noreply@ourdomain.com, "
        "(2) wait 10 minutes and request reset again, (3) confirm the email on the account. "
        "If it still fails, reply with your username (not password) and we'll issue a temporary "
        "access link after identity verification. Do not share passwords over email."
    )
    return {
        "subject": "Password reset email not arriving",
        "body": body,
        "intent": "reset_password",
        "urgency": "high",
        "sentiment": "frustrated",
        "difficulty": "medium",
        "response": response,
        "response_style": "empathetic",
        "department": "Support",
    }


def _tpl_legal_requests(rng: random.Random) -> dict[str, str]:
    body = (
        "Please send our DPA and latest SOC 2 summary for vendor review. "
        "We also need confirmation of subprocessors in the EU."
    )
    response = (
        "I've attached (or will send via secure link) our DPA and SOC 2 summary. "
        "Our EU subprocessors are listed in the Trust Center under Subprocessors. "
        "If your counsel needs a signed copy or redlines, reply and we'll route to Legal."
    )
    return {
        "subject": "Request: DPA and SOC 2 documents",
        "body": body,
        "intent": "provide_legal_documents",
        "urgency": "medium",
        "sentiment": "neutral",
        "difficulty": "medium",
        "response": response,
        "response_style": "formal",
        "department": "Legal",
    }


TEMPLATE_FNS = {
    "customer_support": _tpl_customer_support,
    "refund_requests": _tpl_refund_requests,
    "sales_inquiries": _tpl_sales_inquiries,
    "meeting_scheduling": _tpl_meeting_scheduling,
    "technical_support": _tpl_technical_support,
    "hr_communication": _tpl_hr_communication,
    "recruitment": _tpl_recruitment,
    "vendor_communication": _tpl_vendor_communication,
    "internal_updates": _tpl_internal_updates,
    "project_management": _tpl_project_management,
    "it_requests": _tpl_it_requests,
    "security_alerts": _tpl_security_alerts,
    "finance": _tpl_finance,
    "leave_requests": _tpl_leave_requests,
    "product_feedback": _tpl_product_feedback,
    "feature_requests": _tpl_feature_requests,
    "account_cancellation": _tpl_account_cancellation,
    "subscription_renewal": _tpl_subscription_renewal,
    "password_reset": _tpl_password_reset,
    "legal_requests": _tpl_legal_requests,
}


def _vary_body(rng: random.Random, body: str) -> str:
    """Add light stylistic variation without changing meaning."""
    suffixes = [
        "",
        "\n\nSent from my phone",
        "\n\nPlease treat as urgent if possible.",
        "\n\nCC'ing my manager for visibility.",
        "\n\nHappy to jump on a quick call if easier.",
    ]
    prefixes = ["", "Quick note —\n\n", "Following up:\n\n"]
    if rng.random() < 0.25:
        body = rng.choice(prefixes) + body
    if rng.random() < 0.3:
        body = body + rng.choice(suffixes)
    if rng.random() < 0.15:
        # Extra blank lines / informal spacing
        body = body.replace("\n\n", "\n\n\n", 1)
    return body


def generate_record(idx: int, category: str, rng: random.Random) -> EmailRecord:
    """Generate a single email/response record for a category."""
    fn = TEMPLATE_FNS[category]
    data = fn(rng)
    sender_name, sender_email = _person(rng)
    receiver_name, receiver_email = _person(rng)
    body = _vary_body(rng, data["body"])

    return EmailRecord(
        email_id=_id("email", idx),
        thread_id=_id("thread", idx // 3 + 1),
        sender=f"{sender_name} <{sender_email}>",
        receiver=f"{receiver_name} <{receiver_email}>",
        subject=data["subject"],
        body=body,
        intent=data["intent"],
        urgency=data["urgency"],
        sentiment=data["sentiment"],
        department=data["department"],
        difficulty=data["difficulty"],
        response=data["response"],
        response_style=data["response_style"],
        category=category,
    )


def generate_dataset(
    n_samples: int = 1000,
    seed: int = 42,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """
    Generate a balanced email dataset and write it to CSV.

    Args:
        n_samples: Target number of examples (distributed across categories).
        seed: Random seed for reproducibility.
        output_path: Optional CSV output path.

    Returns:
        DataFrame with all email records.
    """
    rng = random.Random(seed)
    per_cat = n_samples // len(CATEGORIES)
    remainder = n_samples % len(CATEGORIES)

    records: list[EmailRecord] = []
    idx = 1
    for i, category in enumerate(CATEGORIES):
        count = per_cat + (1 if i < remainder else 0)
        for _ in range(count):
            records.append(generate_record(idx, category, rng))
            idx += 1

    rng.shuffle(records)
    # Reassign sequential email_ids after shuffle for cleanliness
    for i, rec in enumerate(records, start=1):
        rec.email_id = _id("email", i)

    df = pd.DataFrame([asdict(r) for r in records])

    settings = get_settings()
    path = output_path or settings.dataset_path
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

    logger.info(
        "Generated %d emails across %d categories -> %s",
        len(df),
        df["category"].nunique(),
        path,
    )
    logger.info("Category distribution:\n%s", df["category"].value_counts().to_string())
    return df


def dataset_fingerprint(df: pd.DataFrame) -> str:
    """Return a short hash of dataset contents for cache invalidation."""
    payload = pd.util.hash_pandas_object(df, index=True).sum()
    return hashlib.sha256(str(payload).encode()).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate email response dataset")
    parser.add_argument("--n", type=int, default=1000, help="Number of samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path",
    )
    args = parser.parse_args()
    generate_dataset(n_samples=args.n, seed=args.seed, output_path=args.output)


if __name__ == "__main__":
    main()
