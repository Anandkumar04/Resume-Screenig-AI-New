"""Compatibility shim for model unpickling.

The saved model pickle expects a top-level `simple_ml` module, but the
implementation lives in `models/simple_ml.py`. Re-export the classes here so
`pickle.load()` can resolve the original module path.
"""

from models.simple_ml import EmbeddingCentroidClassifier, SimpleLabelEncoder

__all__ = ["EmbeddingCentroidClassifier", "SimpleLabelEncoder"]
