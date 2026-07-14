"""Lightweight resume search helper based on keyword overlap.

This keeps the project small and cheap to run on Render's free tier.
"""

import os
import re
from collections import Counter
from typing import List

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def clean_text(text: str) -> str:
    text = re.sub(r'http\S+\s*', ' ', str(text))
    text = re.sub(r'[^\x00-\x7f]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip().lower()


class SemanticMatcher:
    """Simple keyword-overlap matcher for resume search."""

    def __init__(self, dataset_path: str = None):
        self.dataset_path = dataset_path or os.path.join('..', 'resume_dataset.csv')
        self.stop_words = set(ENGLISH_STOP_WORDS)

    def _tokens(self, text: str):
        tokens = re.findall(r'[a-z0-9+#.-]+', clean_text(text))
        return [token for token in tokens if token not in self.stop_words and len(token) > 1]

    def _load_dataset(self) -> pd.DataFrame:
        if not os.path.exists(self.dataset_path):
            return pd.DataFrame()
        df = pd.read_csv(self.dataset_path, encoding='utf-8')
        if 'Resume' not in df.columns:
            return pd.DataFrame()
        df = df.copy()
        df['cleaned_resume'] = df['Resume'].fillna('').astype(str).apply(clean_text)
        return df[df['cleaned_resume'].str.strip() != ''].reset_index(drop=True)

    def rank(self, job_description: str, resumes: List[str] = None, top_k: int = 5) -> List[dict]:
        query_terms = self._tokens(job_description)
        if not query_terms:
            return []

        if resumes is None:
            df = self._load_dataset()
            resumes = df['cleaned_resume'].tolist() if not df.empty else []
        else:
            resumes = [clean_text(text) for text in resumes]

        scores = []
        query_set = set(query_terms)
        for idx, resume_text in enumerate(resumes):
            resume_terms = Counter(self._tokens(resume_text))
            overlap = sum(1 for term in query_set if term in resume_terms)
            score = overlap / max(1, len(query_set))
            scores.append((idx, round(float(score), 4), resume_text))

        scores.sort(key=lambda item: item[1], reverse=True)
        results = []
        for idx, score, resume_text in scores[:top_k]:
            results.append({'index': idx, 'score': score, 'resume': resume_text})
        return results


__all__ = ['SemanticMatcher']
