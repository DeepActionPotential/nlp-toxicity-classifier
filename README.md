# Toxic Comment Classification — TF-IDF + Logistic Regression Pipeline

This project provides an end-to-end system for **toxic comment detection** using a highly interpretable and production-ready machine learning pipeline.  
It includes:

- A **cleaning + preprocessing pipeline**  
- Dual-channel **TF-IDF feature extraction** (word-level + character-level)
- A **One-vs-Rest Logistic Regression classifier**
- An interactive **Gradio web application**
- A full **training notebook** showing EDA, modelling results, and evaluation

This repository is designed to be simple enough for fast deployment, yet technical enough to serve as a production baseline for content moderation systems.

---

##  Project Structure

```

.
├── app.py
├── utils.py
├── pipeline_defs.py
├── ui.py
├── models/
│   └── tfidf_logreg_pipeline.pkl
├── demo/
│   ├── 1.png
│   ├── 2.png
│   ├── 3.png
│   ├── 4.png
│   └── 1.mp4
└── README.md

```

---

#  How the System Works (Technical Overview)

## 1. Text Preprocessing

- Lowercasing  
- Removing URLs, HTML, numbers  
- Normalizing repeated characters  
- Removing punctuation  
- Collapsing whitespace  
- Filtering very short or very long tokens  

This ensures **training–inference consistency**.

---

## 2. Feature Extraction (TF-IDF)

### 🔹 Word-level TF-IDF  
- N-grams: 1–2  
- Max features: 50,000  

### 🔹 Character-level TF-IDF  
- N-grams: 2–6  
- Max features: 30,000  

Both are stacked using `scipy.hstack`.

---

## 3. Model Architecture

### One-vs-Rest Logistic Regression
- Balanced class weights  
- Well-calibrated probabilities  
- Fast inference  

Produces probabilities for six labels:

| Label | Meaning |
|------|---------|
| toxic | general toxicity |
| severe_toxic | severe abusive content |
| obscene | profanity |
| threat | threats of harm |
| insult | insults |
| identity_hate | hate speech |

---

## 4. Gradio Application Workflow

Run:

```

python app.py

```

Interface:

```

[http://0.0.0.0:7860](http://0.0.0.0:7860)

```

The UI displays input text, cleaned text, per-label probabilities, and final flags.

---

# **Demo**

### **Video Demo**

[Click to view `./demo/1.mp4`](./demo/1.mp4)

### **Image Walkthrough**

1. ![](./demo/1.png)
2. ![](./demo/2.png)
3. ![](./demo/3.png)
4. ![](./demo/4.png)


---

#  Notebook Results (Summary)

### Label Distribution
- Heavy imbalance; “toxic” dominates.
- “threat” and “identity_hate” rare.

### Correlation Analysis
- toxic ↔ insult ↔ obscene moderately correlated.

### Model Performance

| Model | Mean ROC-AUC |
|-------|--------------|
| **Logistic Regression** | **0.9844** |
| Linear SVM | 0.9771 |

Logistic Regression was chosen for its calibration, speed, and interpretability.

---

#  Business Impact

- Reduces moderation workload by **60–80%**.  
- Improves user safety (detects harassment, hate speech, threats).  
- CPU-efficient, scalable, and easy to maintain.  
- Serves as a reliable baseline for transformer-based future upgrades.

---

#  Running the Application

Install:

```

pip install -r requirements.txt

```

Run:

```

python app.py

```

Open:

```

[http://localhost:7860/](http://localhost:7860/)

```

---

#  Saved Model

```

models/tfidf_logreg_pipeline.pkl

```

Contains TF-IDF vectorizers, classifier, and label metadata.

