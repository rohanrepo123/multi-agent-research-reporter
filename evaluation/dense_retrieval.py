"""Matched dense and lexical ablations; lazy local models and persistent embedding cache."""
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
from langchain_core.embeddings import Embeddings
from evaluation.retrieval import ARCHITECTURES as LEXICAL_ARCHITECTURES, Retriever

ARCHITECTURES = dict(LEXICAL_ARCHITECTURES)
ARCHITECTURES["tfidf"] = {"name": "TF-IDF baseline", "family": "Lexical", "detail": "No embedding model"}

def preferred_device():
    requested = os.getenv("SENTENCE_TRANSFORMERS_DEVICE", "auto").strip().lower()
    if requested not in {"auto", "cuda", "cpu"}:
        raise ValueError("SENTENCE_TRANSFORMERS_DEVICE must be auto, cuda, or cpu")
    if requested == "cpu":
        return "cpu"
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if requested == "cuda":
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return "cpu"

for backend in ("openai", "bge"):
    for variant in ("dense", "hybrid", "rerank"):
        ARCHITECTURES[backend + "_" + variant] = {"name": backend.upper() + " " + variant,
            "family": "Dense retrieval", "detail": {"dense": "Cosine similarity", "hybrid": "Dense + TF-IDF RRF", "rerank": "Hybrid + local cross encoder"}[variant]}

def resolve_local_model(repo_id, env_var, required_files):
    """Prefer an explicit local snapshot, then resolve a snapshot from HF_HOME."""
    required_files = (required_files,) if isinstance(required_files, str) else tuple(required_files)

    def complete(path):
        return path.is_dir() and all((path / name).is_file() for name in required_files)

    configured = os.getenv(env_var, "").strip()
    if configured:
        path = Path(configured).expanduser()
        if not complete(path):
            raise FileNotFoundError(f"{env_var} does not point to a complete model snapshot: {path}")
        return str(path)

    cache_home = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface"))
    repo_cache = cache_home / "hub" / ("models--" + repo_id.replace("/", "--"))
    ref = repo_cache / "refs" / "main"
    if ref.is_file():
        snapshot = repo_cache / "snapshots" / ref.read_text(encoding="utf-8").strip()
        if complete(snapshot):
            return str(snapshot)
    return repo_id

class BGEEmbeddings(Embeddings):
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.device = preferred_device()
        offline = os.getenv("HF_HUB_OFFLINE", "0").strip() == "1"
        model_path = resolve_local_model("BAAI/bge-small-en-v1.5", "BGE_MODEL_PATH",
                                         ("modules.json", "model.safetensors"))
        self.model = SentenceTransformer(model_path, device=self.device,
                                         local_files_only=offline)
    def embed_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=True).tolist()
    def embed_query(self, text):
        return self.model.encode("Represent this sentence for searching relevant passages: " + text,
                                 normalize_embeddings=True).tolist()

class DenseRetriever:
    def __init__(self, documents):
        self.documents = documents
        self.lexical = Retriever(documents)
        self.backends = {}
        self.reranker = None
        self.device = None
        self.setup = {}

    def initialize(self, backend):
        if backend in self.backends:
            return
        from evaluation.provider_benchmark import emit
        emit("embedding_initializing", backend=backend)
        start = time.perf_counter()
        if backend == "openai":
            from langchain_openai import OpenAIEmbeddings
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small", max_retries=0)
        else:
            embeddings = BGEEmbeddings()
            self.device = embeddings.device
        signature = hashlib.sha256(json.dumps([backend, "v1", self.documents], sort_keys=True).encode()).hexdigest()
        path = Path("evaluation/cache") / (signature + ".json")
        cached = path.exists()
        vectors = json.loads(path.read_text()) if cached else embeddings.embed_documents([d["text"] for d in self.documents])
        if not cached:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(vectors))
        matrix = np.array(vectors, dtype=float)
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        emit("embedding_index_ready", backend=backend, cached=cached, documents=len(self.documents))
        self.backends[backend] = (embeddings, matrix)
        self.setup[backend] = {"index_setup_seconds": time.perf_counter()-start, "document_cache_hit": cached}
        if backend == "bge":
            self.setup[backend]["device"] = embeddings.device

    def retrieve(self, query, architecture, k=3):
        if architecture in LEXICAL_ARCHITECTURES:
            return self.lexical.retrieve(query, architecture=architecture, k=k)
        backend, variant = architecture.split("_")
        self.initialize(backend)
        embeddings, matrix = self.backends[backend]
        from evaluation.provider_benchmark import emit
        emit("query_embedding", backend=backend)
        vector = np.array(embeddings.embed_query(query))
        vector /= max(np.linalg.norm(vector), 1e-12)
        scores = matrix @ vector
        if variant != "dense":
            dense_order = np.argsort(-scores, kind="stable")
            lexical = self.lexical.retrieve(query, k=len(self.documents))
            lookup = {doc["id"]: i for i, doc in enumerate(self.documents)}
            scores = np.zeros(len(self.documents))
            for order in (dense_order, [lookup[d["id"]] for d in lexical]):
                for rank, idx in enumerate(order, 1):
                    scores[idx] += 1/(60+rank)
        selected = np.argsort(-scores, kind="stable")[:max(k, 10) if variant == "rerank" else k]
        if variant == "rerank":
            emit("reranking_started", candidates=len(selected))
            if self.reranker is None:
                from sentence_transformers import CrossEncoder
                offline = os.getenv("HF_HUB_OFFLINE", "0").strip() == "1"
                model_path = resolve_local_model("BAAI/bge-reranker-base", "BGE_RERANKER_PATH",
                                                 ("config.json", "model.safetensors", "tokenizer.json"))
                self.reranker = CrossEncoder(model_path, device=preferred_device(),
                                             local_files_only=offline)
            reranked = self.reranker.predict([(query, self.documents[i]["text"]) for i in selected])
            order = np.argsort(-np.asarray(reranked), kind="stable")[:k]
            return [{**self.documents[selected[j]], "score": float(reranked[j])} for j in order]
        return [{**self.documents[i], "score": float(scores[i])} for i in selected[:k]]
