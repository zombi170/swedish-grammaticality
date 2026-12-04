---
language:
- sv
license: apache-2.0
base_model: AI-Sweden-Models/ModernBERT-base
datasets:
- zombi170/swedish-grammaticality-data
pipeline_tag: text-classification
metrics:
- spearmanr
- roc_auc
---

# Swedish grammaticality scorer

This model gives a Swedish text a score between 0 and 1: high for grammatical text, low for text with grammatical errors. It is [AI-Sweden-Models/ModernBERT-base](https://huggingface.co/AI-Sweden-Models/ModernBERT-base) (150M parameters), fine-tuned with one output logit, and the score is `sigmoid(logit)`.

Code, paper and reproduction steps: [github.com/zombi170/swedish-grammaticality](https://github.com/zombi170/swedish-grammaticality) · Training data: [zombi170/swedish-grammaticality-data](https://huggingface.co/datasets/zombi170/swedish-grammaticality-data)

## Usage

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

name = "zombi170/swedish-grammaticality"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name).eval()
texts = [  # the two examples from the assignment: expected ~0.98 and ~0.3
    "Kommunen har beslutat att bygga en ny förskola i stadsdelen, och arbetet beräknas vara klart till hösten nästa år.",
    "I norröna tid fanns det svält i Oslo och många människor dog inte hade fisk tillgång från England, "
    "medan man hoppades att det skulle komma hem när fisken återvände den nästa. "
    "Norge fick inte några ny fiskelever som kunde vara framme.",
]
with torch.inference_mode():
    batch = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    scores = torch.sigmoid(model(**batch).logits.squeeze(-1))
print(scores.tolist())
```

The repository's `predict.py` does the same for JSONL files: `python predict.py --input test.jsonl --output scores.jsonl`.

## Results

| Test set | Spearman | ROC-AUC |
|---|---|---|
| Assignment test set (120 texts) | 0.806 | 0.962 |
| DaLAJ-GED test (4,371 learner sentences) | 0.721 | 0.916 |

Speed, including model loading, on an Apple M4 Pro CPU: 11,600 texts per minute (1,200 texts); the 120-text test set takes 2.4 s.

## Training

- **Data:** 111,843 texts. These are DaLAJ-GED train, ScaLA-sv, the assignment's training examples, and Swedish Wikipedia and DaLAJ sentences with SALDO-checked synthetic errors.
- **Targets:** 0.95 for correct text, and 0.45, 0.25 and 0.10 for 1, 2 and 3 or more errors. The loss is binary cross-entropy.
- **Hyperparameters:** 2 epochs, effective batch size 32, learning rate 3e-5, 6% warm-up, linear decay, bf16, seed 0.
- **Checkpoint selection:** the best Spearman on DaLAJ-GED dev.

## Limitations

- The synthetic errors are local: inflection, prepositions, word order, deletions and split compounds. The model is weaker on word choice, semantic and discourse errors.
- The training text is mostly encyclopaedic (Wikipedia) and learner Swedish, so other genres may score differently.
- Scores are graded by error count, not calibrated probabilities.
