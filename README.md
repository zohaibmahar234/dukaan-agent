# Dukaan Agent

**Infer-a-Thon with Superlinked — Track 1: Agentic Businesses in India**

An agentic WhatsApp-style assistant for small South Asian retailers (kirana
stores, small D2C sellers) who run their whole business — orders, supplier
negotiation, complaints, payment follow-ups — over informally-typed,
mixed Hindi/Urdu/English WhatsApp chat. Most of them have no structured
data and can't afford a full ERP or an English-only SaaS tool.

**Live demo:** https://claude.ai/artifact/NC9tZEqDSi7VqX3zFrhqL1
(five real pipeline runs, not scripted copy — see "Reproducing the demo" below)

## The problem

A shopkeeper's entire business memory lives in a WhatsApp thread: who still
owes money, which supplier's rate changed, which customer complained twice
about the same product, what's actually in stock right now. None of it is
queryable, so every decision (should I extend credit to this customer again?
should I restock this item?) is made from memory.

## What the agent does

Given one incoming message, it:

1. **Classifies** the message — order / complaint / payment reminder /
   supplier negotiation
2. **Extracts** structured order details (quantity, item) from free text
3. **Retrieves and reranks** catalog matches or the customer's own grounded
   history — combining semantic relevance with live stock, margin, message
   type and recency, all at query time
4. **Checks a guardrail** — an order above a value threshold is held for the
   shop owner's approval rather than auto-confirmed
5. **Drafts a reply** — currently template-based (see note below), designed
   so a real LLM call is a one-function swap

## How Superlinked's SIE is used (mapped to the track brief)

| Capability | Where | How |
|---|---|---|
| **Retrieval** | `src/superlinked_index.py` | Two Superlinked `Index`/`Query` pairs — one over the product catalog, one over per-customer chat history — built from `CustomSpace` (text), `NumberSpace` (stock, margin), `CategoricalSimilaritySpace` (message type) and `RecencySpace` (recency) |
| **Reranking** | `search_catalog()` | Query-time weights blend semantic match with stock level and margin — no manual post-processing pass. Tuning `stock_weight`/`margin_weight` visibly reorders results |
| **Classification** | `classify_message()` | Nearest labelled example by cosine similarity, in the *same* embedding space used for retrieval, instead of a separate model |
| **Extraction** | `agent.extract_order()` | Structured qty/item pulled from free text (swap point for an LLM function-calling step) |
| **Guardrails** | `agent.run_agent()` | Orders above `GUARDRAIL_THRESHOLD_RS` are flagged for owner approval instead of auto-confirmed |

Retrieval of a customer's own history uses Superlinked's native `.filter()`
clause (`chat_message.customer == ...`), registered on the `Index` via its
`fields=` parameter — so a complaint or payment-reminder reply is grounded
in that specific person's messages, not the whole shop's log.

### One honest caveat, stated plainly for judges

Superlinked's `TextSimilaritySpace` normally downloads a sentence-transformers
model from the Hugging Face Hub. The sandbox this was built in had no network
route to huggingface.co (PyPI/GitHub only), so the text spaces here use
Superlinked's `CustomSpace` fed by a deterministic, offline character-n-gram
hashing embedding (see `src/embedder.py`) instead of the hosted model. Every
other piece — `Index`, `Query`, per-space weights, reranking, filtering — is
exactly what you'd write with the hosted model. Swapping back is a one-line
change per space once you're deployed somewhere with model-hub access, and
is worth calling out live if asked rather than glossing over.

Similarly, the "LLM planning" layer the track brief asks for
(frontier-LLM reasoning + Superlinked SIE) is stubbed as clearly-labelled
template replies in `agent.llm_draft_reply()` — no API key/network access to
an LLM provider in the build sandbox. The function signature
(`kind`, `context`) is written so swapping in a real Claude/GPT call is a
single-function change; nothing upstream of it (classification, retrieval,
extraction, guardrail) needs to change.

## Why this should stand out

- Vernacular (Hindi/Urdu/English mixed-script), voice-note-shaped input is a
  genuinely underserved angle — most submissions will be English-only RAG
  chatbots
- It's demo-able in under 3 minutes: messy informal text in, grounded
  structured action out
- It visibly exercises every SIE capability named in the brief, with a
  table judges can check off
- Built by someone who already ships Urdu NLP + full-stack + computer
  vision work professionally — this is a one-evening MVP of a real,
  extensible idea, not a hackathon-only toy

## Project layout

```
data/catalog.json            8 products: name, description, price, stock, margin
data/chat_history.json       10 seed messages across 4 customers/suppliers
data/demo_transcripts.json   output of a real run of agent.py (feeds the UI demo)
src/embedder.py              offline text embedding (see caveat above)
src/superlinked_index.py     Superlinked schemas, spaces, indexes, queries
src/agent.py                 classification -> extraction -> retrieval -> guardrail -> reply
ui/index.html                the published demo page
```

## Reproducing the demo

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install superlinked "pillow<11"
cd src
python superlinked_index.py   # retrieval + reranking + classification sanity checks
python agent.py                # full pipeline over 5 scenarios, writes data/demo_transcripts.json
```

(Needs Python <=3.12 — Superlinked doesn't yet support 3.13.)

## Next steps (post-hackathon)

- Swap `embedder.py` for Superlinked's hosted `TextSimilaritySpace` once
  deployed with model-hub access
- Swap `agent.llm_draft_reply()` for a real LLM call with function-calling
  for extraction
- WhatsApp Business API ingestion + speech-to-text for voice notes
- Persist the index against a real vector DB (Superlinked supports several)
  instead of `InMemoryExecutor`
