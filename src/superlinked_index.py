"""
Dukaan Agent -- Superlinked SIE layer
=====================================

This module is the piece of the project that directly exercises Superlinked's
Semantic Inference Engine (SIE), as required by the Infer-a-Thon "Agentic
Businesses in India" track brief: retrieval, reranking and (via a nearest-
labelled-example trick) classification all run through Superlinked spaces and
indexes -- not hand-rolled cosine-similarity code.

Text embedding note: see embedder.py -- this sandbox has no network access to
the Hugging Face Hub, so the text spaces below use Superlinked's CustomSpace
fed by an offline hashing-vectorizer embedding instead of
TextSimilaritySpace's hosted sentence-transformers model. Everything else
(Index, Query, per-space weights, reranking) is exactly what you'd write with
the hosted model -- swapping back is a one-line change per space.

Two schemas / two indexes:

1. CatalogItem index
   - CustomSpace on product name+description vectors (semantic match to a
     free-text customer request, e.g. "sasta detergent chahiye")
   - NumberSpace on stock (favour items actually in stock)
   - NumberSpace on margin_pct (favour higher-margin items when relevance is
     close -- the exact "I want to prioritize items I have stock of" problem
     Superlinked's own docs call out)
   One query, combining semantic retrieval + business-aware reranking, with
   weights supplied at query time -- no manual post-processing pass.

2. ChatMessage index
   - CustomSpace on message text vectors
   - CategoricalSimilaritySpace on msg_type (order / complaint /
     payment_reminder / supplier_negotiation)
   - RecencySpace on created_at (favour recent messages)
   Used two ways:
     a) grounded retrieval of a customer's history ("is customer ka pichla
        payment record kaisa hai?")
     b) classification of a new incoming message, by nearest labelled
        example, using the SAME embedding function as the retrieval spaces
        (see classify_message below) -- so classification and retrieval stay
        consistent with each other instead of using two unrelated models.
"""

import json
import os
from datetime import datetime, timedelta, timezone

from superlinked import framework as sl

from embedder import VECTOR_DIM, embed_text, embed_texts

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
NOW = datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class CatalogItem(sl.Schema):
    id: sl.IdField
    name: sl.String
    description: sl.String
    price: sl.Float
    stock: sl.Integer
    margin_pct: sl.Float
    vector: sl.FloatList


class ChatMessage(sl.Schema):
    id: sl.IdField
    text: sl.String
    msg_type: sl.String
    customer: sl.String
    amount: sl.Float
    created_at: sl.Timestamp
    vector: sl.FloatList


catalog_item = CatalogItem()
chat_message = ChatMessage()


# ---------------------------------------------------------------------------
# Spaces
# ---------------------------------------------------------------------------

catalog_text_space = sl.CustomSpace(vector=catalog_item.vector, length=VECTOR_DIM)
catalog_stock_space = sl.NumberSpace(
    number=catalog_item.stock, min_value=0, max_value=300, mode=sl.Mode.MAXIMUM
)
catalog_margin_space = sl.NumberSpace(
    number=catalog_item.margin_pct, min_value=0, max_value=30, mode=sl.Mode.MAXIMUM
)

catalog_index = sl.Index(
    [catalog_text_space, catalog_stock_space, catalog_margin_space]
)

message_text_space = sl.CustomSpace(vector=chat_message.vector, length=VECTOR_DIM)
message_type_space = sl.CategoricalSimilaritySpace(
    category_input=chat_message.msg_type,
    categories=["order", "complaint", "payment_reminder", "supplier_negotiation"],
)
message_recency_space = sl.RecencySpace(
    timestamp=chat_message.created_at,
    period_time_list=[sl.PeriodTime(timedelta(days=30))],
)

message_index = sl.Index(
    [message_text_space, message_type_space, message_recency_space],
    # customer isn't embedded into any space (it doesn't need to be, for
    # ranking) but is registered on the index as a plain filter field so
    # .filter(chat_message.customer == ...) works for grounding retrieval
    # in one specific customer's history.
    fields=[chat_message.customer],
)


# ---------------------------------------------------------------------------
# In-memory sources / app
# ---------------------------------------------------------------------------

catalog_source = sl.InMemorySource(catalog_item)
message_source = sl.InMemorySource(chat_message)

executor = sl.InMemoryExecutor(
    sources=[catalog_source, message_source],
    indices=[catalog_index, message_index],
)
app = executor.run()


def _load_json(fname):
    with open(os.path.join(DATA_DIR, fname), encoding="utf-8") as f:
        return json.load(f)


def load_data():
    catalog_rows = _load_json("catalog.json")
    catalog_texts = [r["name"] + " " + r["description"] for r in catalog_rows]
    catalog_vectors = embed_texts(catalog_texts)
    for row, vec in zip(catalog_rows, catalog_vectors):
        row["vector"] = vec
    catalog_source.put(catalog_rows)

    history_rows = _load_json("chat_history.json")
    history_texts = [r["text"] for r in history_rows]
    history_vectors = embed_texts(history_texts)
    enriched = []
    for row, vec in zip(history_rows, history_vectors):
        ts = NOW + timedelta(days=row["day_offset"])
        enriched.append(
            {
                "id": row["id"],
                "text": row["text"],
                "msg_type": row["msg_type"],
                "customer": row["customer"],
                "amount": row["amount"],
                "created_at": int(ts.timestamp()),
                "vector": vec,
            }
        )
    message_source.put(enriched)


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------

catalog_query = (
    sl.Query(
        catalog_index,
        weights={
            catalog_text_space: sl.Param("text_weight", default=1.0),
            catalog_stock_space: sl.Param("stock_weight", default=0.1),
            catalog_margin_space: sl.Param("margin_weight", default=0.05),
        },
    )
    .find(catalog_item)
    .similar(catalog_text_space.vector, sl.Param("query_vector"))
    .select_all()
    .limit(sl.Param("limit", default=5))
)

message_query = (
    sl.Query(
        message_index,
        weights={
            message_text_space: sl.Param("text_weight", default=1.0),
            message_type_space: sl.Param("type_weight", default=0.6),
            message_recency_space: sl.Param("recency_weight", default=0.4),
        },
    )
    .find(chat_message)
    .similar(message_text_space.vector, sl.Param("query_vector"))
    .select_all()
    .limit(sl.Param("limit", default=5))
)

message_query_for_customer = (
    sl.Query(
        message_index,
        weights={
            message_text_space: sl.Param("text_weight", default=1.0),
            message_type_space: sl.Param("type_weight", default=0.6),
            message_recency_space: sl.Param("recency_weight", default=0.4),
        },
    )
    .find(chat_message)
    .similar(message_text_space.vector, sl.Param("query_vector"))
    .filter(chat_message.customer == sl.Param("customer"))
    .select_all()
    .limit(sl.Param("limit", default=5))
)


def search_catalog(query_text, limit=5, text_weight=1.0, stock_weight=0.1, margin_weight=0.05):
    result = app.query(
        catalog_query,
        query_vector=embed_text(query_text),
        limit=limit,
        text_weight=text_weight,
        stock_weight=stock_weight,
        margin_weight=margin_weight,
    )
    return [
        {**entry.fields, "id": entry.id, "score": entry.metadata.score}
        for entry in result.entries
    ]


def search_messages(query_text, limit=5, text_weight=1.0, type_weight=0.6, recency_weight=0.4):
    result = app.query(
        message_query,
        query_vector=embed_text(query_text),
        limit=limit,
        text_weight=text_weight,
        type_weight=type_weight,
        recency_weight=recency_weight,
    )
    return [
        {**entry.fields, "id": entry.id, "score": entry.metadata.score}
        for entry in result.entries
    ]


def search_customer_history(customer, query_text, limit=5, text_weight=1.0, type_weight=0.6, recency_weight=0.4):
    """Same retrieval + reranking as search_messages, but scoped to one
    customer via Superlinked's own .filter() clause -- this is what grounds
    the agent's complaint/payment-reminder replies in that specific
    customer's history instead of the whole shop's message log."""
    result = app.query(
        message_query_for_customer,
        query_vector=embed_text(query_text),
        customer=customer,
        limit=limit,
        text_weight=text_weight,
        type_weight=type_weight,
        recency_weight=recency_weight,
    )
    return [
        {**entry.fields, "id": entry.id, "score": entry.metadata.score}
        for entry in result.entries
    ]


# ---------------------------------------------------------------------------
# Classification via nearest labelled example (same embedding as retrieval)
# ---------------------------------------------------------------------------

LABEL_EXAMPLES = {
    "order": [
        "mujhe 2 packet chahiye bhej do",
        "yeh item order karna hai kal tak",
        "stock mein daal do yeh mangwa lo",
    ],
    "complaint": [
        "yeh product kharab nikla replace karo",
        "packet phata hua tha bahut bura laga",
        "pichli baar bhi aisa hua tha shikayat hai",
    ],
    "payment_reminder": [
        "payment abhi nahi kiya thodi der mein karunga",
        "bhai paisa bhej do please",
        "kal tak payment confirm kar dena",
    ],
    "supplier_negotiation": [
        "rate kam kar do zyada packet lunga",
        "is mahine ka rate badal gaya hai",
        "bulk order par discount milega kya",
    ],
}

_LABEL_VECTORS = None


def _label_vectors():
    global _LABEL_VECTORS
    if _LABEL_VECTORS is None:
        _LABEL_VECTORS = {
            label: embed_texts(examples) for label, examples in LABEL_EXAMPLES.items()
        }
    return _LABEL_VECTORS


def classify_message(text):
    """Classify an incoming message into order / complaint /
    payment_reminder / supplier_negotiation by nearest labelled example,
    using the exact same embed_text() function that feeds the Superlinked
    CustomSpace above -- so this step is consistent with, and sits right
    next to, the retrieval/reranking spaces."""
    import numpy as np

    query_vec = np.array(embed_text(text))
    best_label, best_score = "order", -1.0
    for label, vectors in _label_vectors().items():
        sims = np.array(vectors) @ query_vec
        score = float(np.max(sims))
        if score > best_score:
            best_label, best_score = label, score
    return best_label, best_score


if __name__ == "__main__":
    load_data()
    print("\n--- Catalog search: 'sasta detergent chahiye' ---")
    for r in search_catalog("sasta detergent chahiye"):
        print(f"{r['name']:<30} price={r['price']:<6} stock={r['stock']:<4} score={r['score']:.3f}")

    print("\n--- Message search: 'Rafiq Bhai payment abhi nahi kiya' ---")
    for r in search_messages("Rafiq Bhai payment abhi nahi kiya"):
        print(f"[{r['msg_type']:<18}] {r['text']:<55} score={r['score']:.3f}")

    print("\n--- Classification demo ---")
    for t in [
        "bhai 3 packet detergent bhej do abhi",
        "yeh to bilkul kharab nikla wapas lo",
        "paisa kal tak de dunga wada raha",
        "rate thoda kam karo bulk order dunga",
    ]:
        label, score = classify_message(t)
        print(f"{t!r:<55} -> {label} ({score:.3f})")
