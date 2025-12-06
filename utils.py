import re
import joblib
import numpy as np
import pandas as pd
from typing import List, Dict, Any
from pipeline_defs import TfidfLinearPipeline

DEFAULT_THRESHOLDS = None  #

def load_model(model_path: str):
    """
    Load the serialized pipeline (tfidf_logreg_pipeline.pkl).
    The pipeline must expose:
        - .predict_proba(list_of_texts) -> ndarray (n_samples, n_labels)
        - .label_cols -> list of label names
    """
    pipeline = joblib.load(model_path)
    return pipeline

def clean_input_text(text: str) -> str:
    """
    Basic normalization for user-provided text before scoring.
    We:
    - remove control characters
    - collapse whitespace
    - strip edges
    
    We do NOT censor profanity before inference, because that would
    change the meaning for the classifier.
    """
    if text is None:
        return ""
    # remove ASCII control chars
    text = re.sub(r"[\x00-\x1F\x7F]", " ", text)
    # collapse repeated whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text

def clean_batch(texts: List[str]) -> List[str]:
    """
    Clean a list of input comments.
    Returns only non-empty cleaned strings.
    """
    cleaned = []
    for t in texts:
        t2 = clean_input_text(t)
        if t2:
            cleaned.append(t2)
    return cleaned

def apply_thresholds(
    probas: np.ndarray,
    labels: List[str],
    thresholds: Dict[str, float] = None
) -> pd.DataFrame:
    """
    Convert per-label probabilities into flags.
    Each row: label, probability, flagged (0/1).
    thresholds: dict[label] = custom cutoff (e.g. tuned F1 threshold)
                if None -> default 0.5 for all.
    """
    rows = []
    for i, label in enumerate(labels):
        thr = 0.5 if thresholds is None else thresholds.get(label, 0.5)
        p = probas[i]
        flagged = int(p >= thr)
        rows.append({
            "label": label,
            "probability": float(p),
            "flagged": flagged
        })
    return pd.DataFrame(rows)

def predict_toxicity(
    pipeline,
    user_text: str,
    thresholds: Dict[str, float] = DEFAULT_THRESHOLDS
) -> Dict[str, Any]:
    """
    Run inference for a single comment string.
    Returns:
        cleaned_text: sanitized input the model actually saw
        predictions_table: DataFrame [label, probability, flagged]
        summary: human-readable summary string
    """
    cleaned = clean_input_text(user_text)

    if cleaned == "":
        return {
            "cleaned_text": "",
            "predictions_table": pd.DataFrame(
                columns=["label","probability","flagged"]
            ),
            "summary": "No content provided."
        }

    # pipeline.predict_proba expects a list[str]
    probs = pipeline.predict_proba([cleaned])  # shape (1, n_labels)
    probs = probs[0]  # now shape (n_labels,)

    preds_df = apply_thresholds(
        probas=probs,
        labels=pipeline.label_cols,
        thresholds=thresholds
    )

    toxic_flags = preds_df.loc[preds_df["flagged"] == 1, "label"].tolist()
    if len(toxic_flags) == 0:
        summary = "No toxic categories flagged."
    else:
        summary = "Flagged: " + ", ".join(toxic_flags)

    return {
        "cleaned_text": cleaned,
        "predictions_table": preds_df,
        "summary": summary
    }
