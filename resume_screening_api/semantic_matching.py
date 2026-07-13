import os
import sqlite3
import hashlib
import numpy as np
from io import BytesIO
from typing import List, Optional

from sentence_transformers import SentenceTransformer

# Simple SQLite-backed embedding cache. Stores (text_hash, text, model_name, embedding_bytes)
DEFAULT_DB = os.path.join(os.path.dirname(__file__), 'embeddings_cache.db')


def _ensure_db(path: str = DEFAULT_DB):
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS embeddings (
            id INTEGER PRIMARY KEY,
            text_hash TEXT UNIQUE,
            text TEXT,
            model_name TEXT,
            embedding BLOB
        )
        """
    )
    conn.commit()
    return conn


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _serialize_embedding(vec: np.ndarray) -> bytes:
    bio = BytesIO()
    # Save as float32 for space
    np.save(bio, vec.astype(np.float32), allow_pickle=False)
    return bio.getvalue()


def _deserialize_embedding(blob: bytes) -> np.ndarray:
    bio = BytesIO(blob)
    bio.seek(0)
    return np.load(bio)


class SemanticMatcher:
    """Provides sentence-transformers embeddings with an on-disk SQLite cache

    Usage:
      matcher = SemanticMatcher(model_name='all-MiniLM-L6-v2')
      rankings = matcher.rank(job_description, list_of_resume_texts)
    """

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', db_path: str = DEFAULT_DB):
        self.model_name = model_name
        self._model: Optional[SentenceTransformer] = None
        self.db_path = db_path
        _ensure_db(self.db_path).close()

    def load_model(self):
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _get_cached(self, text: str) -> Optional[np.ndarray]:
        conn = sqlite3.connect(self.db_path)
        h = _text_hash(text)
        cur = conn.execute('SELECT embedding FROM embeddings WHERE text_hash=? AND model_name=?', (h, self.model_name))
        row = cur.fetchone()
        conn.close()
        if row:
            try:
                return _deserialize_embedding(row[0])
            except Exception:
                return None
        return None

    def _set_cached(self, text: str, vec: np.ndarray):
        conn = sqlite3.connect(self.db_path)
        h = _text_hash(text)
        try:
            conn.execute(
                'INSERT OR REPLACE INTO embeddings (text_hash, text, model_name, embedding) VALUES (?,?,?,?)',
                (h, text, self.model_name, _serialize_embedding(vec)),
            )
            conn.commit()
        finally:
            conn.close()

    def embed_text(self, text: str, use_cache: bool = True) -> np.ndarray:
        """Return embedding for a single text, using cache when available."""
        if use_cache:
            cached = self._get_cached(text)
            if cached is not None:
                return cached

        model = self.load_model()
        vec = model.encode([text], convert_to_numpy=True, show_progress_bar=False)[0]
        if use_cache:
            try:
                self._set_cached(text, vec)
            except Exception:
                # Cache failures should not break functionality
                pass
        return vec

    def embed_texts(self, texts: List[str], use_cache: bool = True) -> np.ndarray:
        """Embed multiple texts, caching each result individually."""
        embeddings = []
        to_compute = []
        compute_indices = []

        for i, t in enumerate(texts):
            if use_cache:
                cached = self._get_cached(t)
                if cached is not None:
                    embeddings.append(cached)
                    continue
            # mark for compute
            embeddings.append(None)
            to_compute.append(t)
            compute_indices.append(i)

        if to_compute:
            model = self.load_model()
            computed = model.encode(to_compute, convert_to_numpy=True, show_progress_bar=False)
            for idx, vec in zip(compute_indices, computed):
                embeddings[idx] = vec
                if use_cache:
                    try:
                        self._set_cached(texts[idx], vec)
                    except Exception:
                        pass

        return np.vstack(embeddings)

    @staticmethod
    def _cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        # normalize both
        q = query_vec / np.linalg.norm(query_vec)
        m = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        return (m @ q).ravel()

    def rank(self, job_description: str, resumes: List[str], top_k: int = 5, use_cache: bool = True) -> List[dict]:
        """Return top_k resumes ranked by semantic similarity to the job_description.

        Returns a list of dicts: {'index': int, 'score': float, 'resume': str}
        """
        if not resumes:
            return []

        qv = self.embed_text(job_description, use_cache=use_cache)
        rvs = self.embed_texts(resumes, use_cache=use_cache)

        sims = self._cosine_similarity(qv, rvs)
        top_idx = np.argsort(sims)[::-1][:min(top_k, len(resumes))]

        results = []
        for idx in top_idx:
            results.append({'index': int(idx), 'score': float(sims[int(idx)]), 'resume': resumes[int(idx)]})
        return results


__all__ = ['SemanticMatcher']
