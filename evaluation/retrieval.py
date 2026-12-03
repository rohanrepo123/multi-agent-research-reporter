"""Four lexical RAG architectures over a fixed, labelled evidence corpus.

No gold verdict, rationale, or gold IDs enter retrieval or generation prompts.
TF-IDF is lexical retrieval, not a pretrained dense embedding model.
"""
from __future__ import annotations

import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ARCHITECTURES = {
    "tfidf": {"name": "TF-IDF baseline", "detail": "Word n-gram retrieval", "family": "Lexical"},
    "hybrid_rrf": {"name": "Hybrid RRF", "detail": "Word + character ranks fused with RRF", "family": "Rank fusion"},
    "mmr": {"name": "Diversity / MMR", "detail": "Relevance balanced against redundant evidence", "family": "Diversity"},
    "parent_child": {"name": "Parent–child", "detail": "Retrieve sentences, return complete parent records", "family": "Hierarchical"},
}


def make_corpus(cases):
    return [{"id": case["id"] + "_" + source["id"], "text": source["text"]}
            for case in cases for source in case["sources"]]


class Retriever:
    def __init__(self, documents):
        if not documents or len({d["id"] for d in documents}) != len(documents):
            raise ValueError("Corpus must be nonempty and have unique document IDs.")
        self.documents = documents
        self.word = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.words = self.word.fit_transform(d["text"] for d in documents)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.chars = self.char.fit_transform(d["text"] for d in documents)
        self.sentences, self.parents = [], []
        for i, doc in enumerate(documents):
            for sentence in re.split(r"(?<=[.!?])\s+", doc["text"]):
                if sentence.strip():
                    self.sentences.append(sentence)
                    self.parents.append(i)
        self.child = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.children = self.child.fit_transform(self.sentences)

    def retrieve(self, query, architecture="tfidf", k=3):
        if architecture not in ARCHITECTURES:
            raise ValueError("Unknown retrieval architecture.")
        k = min(max(1, k), len(self.documents))
        scores = (self.words @ self.word.transform([query]).T).toarray().ravel()
        if architecture == "hybrid_rrf":
            other = (self.chars @ self.char.transform([query]).T).toarray().ravel()
            fused = np.zeros(len(scores))
            for ranking in (scores, other):
                for rank, idx in enumerate(np.argsort(-ranking, kind="stable"), 1):
                    fused[idx] += 1 / (60 + rank)
            scores = fused
        elif architecture == "parent_child":
            child_scores = (self.children @ self.child.transform([query]).T).toarray().ravel()
            scores = np.zeros(len(self.documents))
            for i, score in enumerate(child_scores):
                scores[self.parents[i]] = max(scores[self.parents[i]], score)
        if architecture == "mmr":
            similarities = (self.words @ self.words.T).toarray()
            selected = []
            remaining = list(range(len(scores)))
            while len(selected) < k:
                idx = max(remaining, key=lambda i: 0.7 * scores[i] -
                          0.3 * max((similarities[i, j] for j in selected), default=0))
                selected.append(idx)
                remaining.remove(idx)
        else:
            selected = np.argsort(-scores, kind="stable")[:k].tolist()
        return [{**self.documents[i], "score": round(float(scores[i]), 6)} for i in selected]
