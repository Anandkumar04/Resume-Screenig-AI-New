import numpy as np


class SimpleLabelEncoder:
    """Lightweight label encoder with sklearn-like API."""

    def __init__(self):
        self.classes_ = np.array([])
        self.class_to_idx_ = {}

    def fit(self, y):
        classes = sorted({str(label) for label in y})
        self.classes_ = np.array(classes)
        self.class_to_idx_ = {label: idx for idx, label in enumerate(classes)}
        return self

    def fit_transform(self, y):
        self.fit(y)
        return self.transform(y)

    def transform(self, y):
        return np.array([self.class_to_idx_[str(label)] for label in y], dtype=np.int32)

    def inverse_transform(self, y_idx):
        return np.array([self.classes_[int(idx)] for idx in y_idx])


class EmbeddingCentroidClassifier:
    """Classifier that uses cosine similarity to class centroids."""

    def __init__(self):
        self.centroids_ = None
        self.classes_ = None

    @staticmethod
    def _normalize(arr):
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return arr / norms

    @staticmethod
    def _softmax(logits):
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int32)

        self.classes_ = np.unique(y)
        centroids = []
        for class_id in self.classes_:
            class_vectors = X[y == class_id]
            centroid = class_vectors.mean(axis=0)
            centroids.append(centroid)

        self.centroids_ = self._normalize(np.vstack(centroids).astype(np.float32))
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        X_norm = self._normalize(X)
        similarities = np.matmul(X_norm, self.centroids_.T)
        return self._softmax(similarities)

    def predict(self, X):
        proba = self.predict_proba(X)
        class_indices = np.argmax(proba, axis=1)
        return self.classes_[class_indices]
