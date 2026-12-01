import re
import torch
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


class IndicHybridRetriever:
    def __init__(self, passages: list[dict], model_name: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"):
        self.passages = passages
        self.texts = [p["text"] for p in passages]

        # 1. Lexical Index (BM25)
        tokenized_corpus = [self._tokenize(text) for text in self.texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. Multilingual Dense Index (Apple Silicon M4 MPS accelerated)
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.encoder = SentenceTransformer(model_name, device=device)
        embeddings = self.encoder.encode(self.texts, normalize_embeddings=True, show_progress_bar=False)
        self.embeddings = np.array(embeddings, dtype="float32")

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    @staticmethod
    def _min_max_norm(scores: np.ndarray) -> np.ndarray:
        min_s, max_s = np.min(scores), np.max(scores)
        if max_s - min_s < 1e-9:
            return np.zeros_like(scores)
        return (scores - min_s) / (max_s - min_s)

    def retrieve(self, query: str, mode: str = "hybrid", top_k: int = 3, alpha: float = 0.35) -> list[dict]:
        """
        mode: 'lexical' | 'dense' | 'hybrid'
        Score(p) = alpha * Score_lexical + (1 - alpha) * Score_semantic
        """
        tokenized_query = self._tokenize(query)
        bm25_raw = np.array(self.bm25.get_scores(tokenized_query), dtype="float32")
        bm25_norm = self._min_max_norm(bm25_raw)

        q_emb = self.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False).astype("float32")
        dense_raw = np.dot(self.embeddings, q_emb[0])
        dense_norm = self._min_max_norm(dense_raw)

        if mode == "lexical":
            final_scores = bm25_raw
        elif mode == "dense":
            final_scores = dense_raw
        elif mode == "hybrid":
            final_scores = alpha * bm25_norm + (1.0 - alpha) * dense_norm
        else:
            raise ValueError("Mode must be 'lexical', 'dense', or 'hybrid'")

        top_indices = np.argsort(final_scores)[::-1][:top_k]
        results = []
        for rank, idx in enumerate(top_indices, start=1):
            item = dict(self.passages[idx])
            item["rank"] = rank
            item["score"] = float(final_scores[idx])
            item["dense_sim"] = float(dense_raw[idx])
            item["bm25_score"] = float(bm25_raw[idx])
            results.append(item)
        return results