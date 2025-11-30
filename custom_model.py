# custom_model.py
import pandas as pd
from sklearn.pipeline import Pipeline

class ThresholdedPipeline:
    def __init__(self, pipeline, threshold=0.5):
        self.pipeline = pipeline
        self.threshold = threshold

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)

    def predict(self, X):
        probs = self.pipeline.predict_proba(X)[:, 1]
        return (probs >= self.threshold).astype(int)