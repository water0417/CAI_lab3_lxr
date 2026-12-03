from __future__ import annotations

import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.metrics import confusion_matrix, f1_score


def classification(logits, labels, bins=15):
    logits, labels = np.asarray(logits, dtype=np.float64), np.asarray(labels)
    probabilities = softmax(logits, axis=1)
    prediction = probabilities.argmax(1)
    confidence = probabilities.max(1)
    correct = prediction == labels
    cm = confusion_matrix(labels, prediction, labels=np.arange(10))
    ece, reliability = 0., []
    for low, high in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        mask = (confidence >= low) & (confidence < high if high < 1 else confidence <= high)
        count = int(mask.sum())
        acc = float(correct[mask].mean()) if count else 0.
        conf = float(confidence[mask].mean()) if count else 0.
        ece += count / len(labels) * abs(acc - conf)
        reliability.append({"lower": float(low), "upper": float(high), "count": count,
                            "accuracy": acc, "confidence": conf})
    ranked = np.argsort(-confidence, kind="stable")
    risk = 1 - np.cumsum(correct[ranked]) / np.arange(1, len(labels) + 1)
    return {"n": len(labels), "accuracy": float(correct.mean()),
            "macro_f1": float(f1_score(labels, prediction, labels=np.arange(10), average="macro", zero_division=0)),
            "nll": float((logsumexp(logits, axis=1) - logits[np.arange(len(labels)), labels]).mean()),
            "ece": float(ece), "aurc": float(risk.mean()), "confusion_matrix": cm.tolist(),
            "per_class_accuracy": np.divide(cm.diagonal(), cm.sum(1), out=np.zeros(10, dtype=float), where=cm.sum(1)>0).tolist(),
            "reliability": reliability}


def paired_comparison(logits_a, logits_b, labels, seed=20261201, bootstrap=2000):
    from scipy.stats import binomtest
    a, b = logits_a.argmax(1) == labels, logits_b.argmax(1) == labels
    diff = b.astype(float) - a.astype(float)
    rng = np.random.default_rng(seed)
    samples = np.array([rng.choice(diff, len(diff), replace=True).mean() for _ in range(bootstrap)])
    a_only, b_only = int((a & ~b).sum()), int((~a & b).sum())
    p = float(binomtest(b_only, a_only + b_only, .5).pvalue) if a_only + b_only else 1.
    return {"accuracy_difference_b_minus_a": float(diff.mean()),
            "paired_bootstrap_95_ci": np.quantile(samples, [.025, .975]).tolist(),
            "a_only_correct": a_only, "b_only_correct": b_only, "mcnemar_exact_p": p,
            "interpretation": "Conditional on these trained checkpoints; does not include training-seed uncertainty."}
