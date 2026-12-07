"""
Dukaan Agent -- planning/orchestration layer
=============================================

This is the "agentic" half of the submission: given one incoming WhatsApp-
style message, it decides what kind of message it is, pulls the grounded
context it needs from Superlinked, extracts structured data, checks a
guardrail, and drafts an action/reply.

LLM note: the hackathon brief asks you to combine a frontier LLM (planning
and reasoning) with Superlinked's SIE (retrieval, reranking, classification,
extraction, guardrails). This file is written so the LLM slot is a single
pluggable function -- `llm_draft_reply()` below -- with a clearly-labelled
template-based fallback used for this offline demo (no API key / no network
access to a model provider in the build sandbox). Swap in a real call to
Claude/GPT/etc. by replacing that one function; everything upstream of it
(classification, retrieval, extraction, guardrail) is unchanged and already
runs for real through Superlinked.
"""

import os
import re

from superlinked_index import (
    classify_message,
    load_data,
    search_catalog,
    search_customer_history,
)

GUARDRAIL_THRESHOLD_RS = 250.0  # orders above this need the owner's one-tap approval

ITEM_PATTERNS = [
    # "2 packet Ghadi detergent", "3 packet detergent"
    re.compile(r"(?P<qty>\d+)\s*packet\s*(?P<item>[a-zA-Z ]+?)(?:\s+bhej|\s+chahiye|$)"),
]


def extract_order(text):
    """Structured-extraction stub: pulls (qty, item_hint) out of free text
    with a couple of regexes tuned to this corpus's phrasing. In production
    this step is exactly where an LLM call (function-calling / structured
    output) replaces the regex -- the rest of the pipeline doesn't change."""
    for pattern in ITEM_PATTERNS:
        m = pattern.search(text)
        if m:
            return {"qty": int(m.group("qty")), "item_hint": m.group("item").strip()}
    return {"qty": None, "item_hint": text}


def llm_draft_reply(kind, context):
    """Pluggable 'LLM planning' slot. Swap this for a real call to an LLM API
    (pass `kind` + `context` as the prompt) once you have network/API-key
    access. Kept as clear templates here so the whole pipeline runs offline
    and deterministically for the hackathon demo."""
    if kind == "order":
        item = context["matched_item"]
        if context["needs_approval"]:
            return (
                f"Order samajh gaya: {context['qty']}x {item['name']} "
                f"(Rs {item['price']*context['qty']:.0f}). Yeh amount threshold se zyada hai, "
                f"isliye dukaan malik ki approval chahiye -- unhe notify kar diya gaya hai."
            )
        return (
            f"Theek hai, {context['qty']}x {item['name']} confirm kar diya gaya hai "
            f"(Rs {item['price']*context['qty']:.0f}, stock mein {item['stock']} available hain)."
        )
    if kind == "complaint":
        prior = context["prior_complaints"]
        if prior:
            return (
                "Yeh is customer ki dusri complaint hai isi tarah ke item par -- "
                "flag kar diya gaya hai supplier quality check ke liye, aur turant replace bhej rahe hain."
            )
        return "Maaf kijiye, hum isse replace kar denge -- turant naya packet bhej rahe hain."
    if kind == "payment_reminder":
        history = context["payment_history"]
        late_count = sum(1 for h in history if "bhool" in h["text"] or "thodi der" in h["text"])
        if late_count >= 2:
            return (
                "Note: is customer ka payment pattern baar baar late raha hai -- "
                "agli baar advance ya COD recommend karein."
            )
        return "Theek hai, payment ka wait kar rahe hain, reminder note kar diya gaya."
    if kind == "supplier_negotiation":
        return (
            "Supplier ka rate history dekh kar counter-offer draft kiya gaya hai "
            "bulk-order discount maangte hue."
        )
    return "Message receive hua, process kar rahe hain."


def _strip_vectors(rows):
    """Drop the raw embedding floats before the trace leaves this module --
    they're needed for Superlinked's scoring, not for display."""
    return [{k: v for k, v in r.items() if k != "vector"} for r in rows]


def run_agent(message_text, customer="Unknown"):
    """Full pipeline for one incoming message. Returns a dict describing
    every step -- useful both for the console demo and for driving the UI
    transcript."""
    trace = {"input": message_text, "customer": customer}

    # 1. Classification (Superlinked-backed, see classify_message)
    msg_type, conf = classify_message(message_text)
    trace["classification"] = {"type": msg_type, "confidence": round(conf, 3)}

    if msg_type == "order":
        extracted = extract_order(message_text)
        trace["extraction"] = extracted

        # 2. Retrieval + reranking over the catalog (Superlinked)
        catalog_hits = search_catalog(extracted["item_hint"] or message_text, limit=3)
        trace["catalog_matches"] = _strip_vectors(catalog_hits)
        top_item = catalog_hits[0] if catalog_hits else None

        qty = extracted["qty"] or 1
        order_value = (top_item["price"] * qty) if top_item else 0.0
        needs_approval = order_value > GUARDRAIL_THRESHOLD_RS
        trace["guardrail"] = {
            "order_value": round(order_value, 2),
            "threshold": GUARDRAIL_THRESHOLD_RS,
            "needs_approval": needs_approval,
        }

        reply = llm_draft_reply(
            "order",
            {"qty": qty, "matched_item": top_item, "needs_approval": needs_approval},
        )
        trace["reply"] = reply
        return trace

    if msg_type == "complaint":
        history = search_customer_history(customer, message_text, limit=5)
        prior = [h for h in history if h["msg_type"] == "complaint"]
        trace["retrieved_history"] = _strip_vectors(history)
        trace["reply"] = llm_draft_reply("complaint", {"prior_complaints": prior})
        return trace

    if msg_type == "payment_reminder":
        history = search_customer_history(customer, message_text, limit=5)
        trace["retrieved_history"] = _strip_vectors(history)
        trace["reply"] = llm_draft_reply("payment_reminder", {"payment_history": history})
        return trace

    if msg_type == "supplier_negotiation":
        history = search_customer_history(customer, message_text, limit=5)
        trace["retrieved_history"] = _strip_vectors(history)
        trace["reply"] = llm_draft_reply("supplier_negotiation", {"history": history})
        return trace

    trace["reply"] = llm_draft_reply("other", {})
    return trace


if __name__ == "__main__":
    load_data()
    demo_messages = [
        ("Rafiq Bhai", "bhai 3 packet detergent bhej do abhi sasta wala"),
        ("Sunita Devi", "yeh Tide ka packet bilkul kharab nikla wapas lo"),
        ("Rafiq Bhai", "payment abhi nahi kiya thodi der mein karunga"),
        ("Suresh Supplier", "rate thoda kam karo bulk order dunga"),
        ("Anita Store", "mujhe 2 packet Surf Excel chahiye kal tak"),
    ]
    import json

    transcripts = []
    for customer, text in demo_messages:
        result = run_agent(text, customer=customer)
        transcripts.append(result)
        print(f"\n=== {customer}: {text!r} ===")
        print(json.dumps(result, indent=2, ensure_ascii=False))

    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "demo_transcripts.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(transcripts, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(transcripts)} transcripts to {out_path}")
