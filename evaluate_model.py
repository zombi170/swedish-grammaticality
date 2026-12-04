"""Evaluate a model on the two human-labelled test sets that are never trained on.

    python evaluate_model.py --model models/base [--output models/base/eval.json]

* toy test (data/test.jsonl + data/test_labels.jsonl): the assignment's 120 held-out examples.
* DaLAJ-GED test (Volodina et al. 2023): 4,371 learner sentences. Spearman uses the graded target
  (0.95 / 0.45 / 0.25 / 0.10 by number of annotated error categories). The AUC is also reported
  per error category, with each category's sentences compared against all correct sentences.
"""
import argparse
import json

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from swegram import sources
from swegram.config import DATA_DIR
from swegram.modeling import load_model, score_texts

DALAJ_CATEGORIES = {"L": "lexical", "M": "morphology", "S": "syntax", "O": "orthography", "P": "punctuation"}


def metrics(targets, labels_good, scores) -> dict:
    return {"spearman": spearmanr(targets, scores).correlation, "auc": roc_auc_score(labels_good, scores),
            "n": len(scores)}


def toy_test(tok, model) -> dict:
    texts = {r["id"]: r["text"] for r in map(json.loads, open(DATA_DIR / "test.jsonl", encoding="utf-8"))}
    labels = list(map(json.loads, open(DATA_DIR / "test_labels.jsonl", encoding="utf-8")))
    scores = score_texts([texts[r["id"]] for r in labels], tok, model)
    return metrics([r["score"] for r in labels], [r["label"] == "good" for r in labels], scores)


def dalaj_test(tok, model) -> dict:
    rows = sources.load_dalaj("test")
    scores = score_texts([r["text"] for r in rows], tok, model)
    good = np.array([r["label"] == "good" for r in rows])
    result = metrics([r["score"] for r in rows], good, scores)
    for code, name in DALAJ_CATEGORIES.items():
        mask = good | np.array([r["error_categories"] == [code] for r in rows])  # single-category errors
        result[f"auc_{name}"] = roc_auc_score(good[mask], scores[mask])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="local directory or Hugging Face model ID")
    parser.add_argument("--output", help="optional JSON file for the metrics")
    args = parser.parse_args()

    tok, model = load_model(args.model)
    results = {"model": args.model, "toy_test": toy_test(tok, model), "dalaj_test": dalaj_test(tok, model)}

    toy, dalaj = results["toy_test"], results["dalaj_test"]
    print("\n| Toy Spearman | Toy AUC | DaLAJ Spearman | DaLAJ AUC | "
          + " | ".join(f"AUC {n}" for n in DALAJ_CATEGORIES.values()) + " |")
    print("|---" * (4 + len(DALAJ_CATEGORIES)) + "|")
    print(f"| {toy['spearman']:.3f} | {toy['auc']:.3f} | {dalaj['spearman']:.3f} | {dalaj['auc']:.3f} | "
          + " | ".join(f"{dalaj[f'auc_{n}']:.3f}" for n in DALAJ_CATEGORIES.values()) + " |")
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
