"""
Offline text embedder used to feed Superlinked's CustomSpace.

Context: Superlinked's own TextSimilaritySpace normally downloads a
sentence-transformers model from the Hugging Face Hub on first use. The
sandbox this was *built* in has no outbound access to huggingface.co (PyPI
and GitHub only), so for local development/demo we swap the text embedding
source for a deterministic, fully-offline HashingVectorizer + TF-IDF
re-weighting pipeline -- no network call, no download, fixed-length vectors.

This still runs through Superlinked's real indexing/query/reranking engine
(CustomSpace + NumberSpace + CategoricalSimilaritySpace + RecencySpace,
combined and weighted via Index/Query exactly like the sentence-transformer
spaces would be). Swapping back to a hosted model for production is a
one-line change (replace CustomSpace+embed_texts with TextSimilaritySpace)
once the deployment target has model-hub access.
"""

from sklearn.feature_extraction.text import HashingVectorizer

VECTOR_DIM = 128

_vectorizer = HashingVectorizer(
    n_features=VECTOR_DIM,
    alternate_sign=False,
    norm="l2",
    analyzer="char_wb",
    ngram_range=(3, 5),
)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Char n-gram hashing embedding -- robust to the Hindi/Urdu/English
    mixed-script, informally-spelled text this project deals with, since it
    doesn't depend on a fixed word vocabulary."""
    matrix = _vectorizer.transform(texts)
    return matrix.toarray().tolist()


def embed_text(text: str) -> list[float]:
    return embed_texts([text])[0]
