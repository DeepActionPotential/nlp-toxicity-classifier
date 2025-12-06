import numpy as np
import pandas as pd
from scipy.sparse import hstack

class TfidfLinearPipeline:
    """
    Wrapper for:
      - word_vectorizer  (TfidfVectorizer or similar)
      - char_vectorizer  (TfidfVectorizer or similar)
      - clf              (OneVsRestClassifier(LogisticRegression) or similar)
      - label_cols       (list of str)
    Provides:
      - predict_proba(texts: List[str]) -> np.ndarray [n_samples, n_labels]
      - predict_labels(texts: List[str], thresholds: dict|None) -> DataFrame
    """

    def __init__(self, word_vectorizer, char_vectorizer, clf, label_cols):
        self.word_vectorizer = word_vectorizer
        self.char_vectorizer = char_vectorizer
        self.clf = clf
        self.label_cols = label_cols

    def _vectorize(self, texts):
        # texts: list of raw strings
        X_word = self.word_vectorizer.transform(texts)
        X_char = self.char_vectorizer.transform(texts)
        return hstack([X_word, X_char])

    def predict_proba(self, texts):
        """
        Returns probabilities for each label.
        Output shape: (n_samples, n_labels)
        """
        X = self._vectorize(texts)
        return self.clf.predict_proba(X)

    def predict_labels(self, texts, thresholds=None):
        """
        thresholds: dict {label: threshold} or None (defaults to 0.5)
        Returns DataFrame of binary predictions per label.
        """
        probs = self.predict_proba(texts)  # (n_samples, n_labels)
        preds_bin = []
        for i, label in enumerate(self.label_cols):
            thr = 0.5 if thresholds is None else thresholds.get(label, 0.5)
            preds_bin.append((probs[:, i] >= thr).astype(int))
        preds_bin = np.stack(preds_bin, axis=1)
        return pd.DataFrame(preds_bin, columns=self.label_cols)
