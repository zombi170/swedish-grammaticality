# Swedish Grammaticality Scoring

Given a Swedish text, `predict.py` outputs a score between 0 and 1. Correct Swedish gets a high score, and text with grammatical errors gets a low one. The score comes from a fine-tuned Swedish encoder. It was trained on human-labelled learner and treebank data, plus synthetic errors that are each checked against the SALDO morphological lexicon. The method and the experiments are described in the paper: [`paper/paper.pdf`](paper/paper.pdf).

- **Model:** [`zombi170/swedish-grammaticality`](https://huggingface.co/zombi170/swedish-grammaticality), fine-tuned [ModernBERT-base](https://huggingface.co/AI-Sweden-Models/ModernBERT-base), 150M parameters
- **Training data:** [`zombi170/swedish-grammaticality-data`](https://huggingface.co/datasets/zombi170/swedish-grammaticality-data), CC-BY-SA-4.0

## Usage

```bash
conda create -n swegram python=3.11 -y && conda activate swegram
pip install -r requirements.txt
python predict.py --input data/test.jsonl --output scores.jsonl   # downloads the model from the Hub
python evaluate.py                                                # Spearman, ROC-AUC, samples/min
```

Each input line is `{"id": ..., "text": ...}`, and each output line is `{"id": ..., "score": <float in [0, 1]>}`. `predict.py --model <dir or Hub ID>` scores with another model, and `--device cpu|mps|cuda` picks the hardware (by default the fastest one available).

## Results

All numbers are on test sets that were never used for training or model selection. Speed is measured with `evaluate.py`, timing the whole `predict.py` run including model loading, on an Apple M4 Pro. For the speed numbers, the 120 test texts are repeated 10× to give 1,200 texts.

| Model | Params | Toy test Spearman / AUC | DaLAJ-GED test Spearman / AUC | Texts/min CPU | Texts/min GPU |
|---|---|---|---|---|---|
| Baseline (frozen ModernBERT-large + SVR) | 395M | 0.528 / 0.783 | – | – | – |
| ELECTRA-small | 16M | **0.825** / 0.959 | 0.674 / 0.889 | **27,700** | **28,100** |
| ModernBERT-base | 150M | 0.806 / 0.962 | 0.721 / 0.916 | 11,600 | 19,900 |
| ModernBERT-large | 395M | 0.814 / **0.968** | **0.763 / 0.940** | 6,000 | 12,700 |
| *Ablation: human-labelled data only* | | | | | |
| ELECTRA-small | 16M | 0.720 / 0.892 | 0.712 / 0.911 | | |
| ModernBERT-base | 150M | 0.751 / 0.911 | 0.738 / 0.927 | | |

The synthetic errors improve the toy-test Spearman by 0.105 (small) and 0.055 (base). In both cases the 95% bootstrap interval is above zero. They slightly lower the score on DaLAJ-GED, whose errors are real learner errors. On the toy test the three model sizes are statistically tied. On DaLAJ-GED test, each larger model is significantly better: base is 0.046 above small, and large is 0.042 above base.

## Reproducing from scratch

Everything is seeded (`swegram/config.py`, `SEED = 0`) and all dependencies are pinned. On Apple GPUs (MPS) the kernels are not bit-exact, so reruns can differ slightly.

```bash
python build_data.py            # downloads the sources (~1 GB), writes data/build/train.jsonl + stats.json
bash run_experiments.sh         # trains + evaluates every model in the table (~4 h on an M4 Pro)
python evaluate_model.py --model models/base   # toy test + DaLAJ-GED test for one model
```

`run_experiments.sh` skips models that are already finished, and resumes an interrupted run from its last checkpoint. To train a single model:

```bash
python train.py --bf16 --model AI-Sweden-Models/ModernBERT-base --output models/base
python train.py --bf16 --model AI-Sweden-Models/ModernBERT-base --sources dalaj scala --output models/base-human-only  # ablation
```

The selected checkpoint is the one with the best Spearman on the DaLAJ-GED dev split. The assignment's toy training set is always part of the training data. The toy test set and DaLAJ-GED test are used only for evaluation, and `build_data.py` removes any training text that also appears in them.

## How the training data is made

The author does not speak Swedish, so every label comes either from a published human annotation or from a mechanical, lexicon-checked edit. Each synthetic row stores its edits (rule, word before, word after) for auditing.

| Source | Correct | Incorrect | Label |
|---|---|---|---|
| [DaLAJ-GED](https://huggingface.co/datasets/sbx/superlim-2) train | 16,788 | 17,294 | linguist annotation; error count = number of error categories |
| [ScaLA-sv](https://huggingface.co/datasets/mteb/multilingual-scala-classification) | 3,722 | 3,723 | treebank sentence vs. copy with a word swap or deletion |
| Swedish Wikipedia passages + synthetic errors | 29,935 | 29,993 | 1–3 edits per passage |
| Correct DaLAJ-GED sentences + synthetic errors | – | 9,910 | 1–3 edits per sentence |
| Assignment toy train set | 478 | | given scores |

Targets: 0.95 for correct text, and 0.45, 0.25 and 0.10 for 1, 2 and 3 or more errors. The model learns them with binary cross-entropy, and sigmoid(logit) is the score.

The synthetic edit types, implemented in [`swegram/corruptions.py`](swegram/corruptions.py):

- **Inflection swap:** another form of the same [SALDO](https://spraakbanken.gu.se/en/resources/saldom) lemma, covering noun definiteness, article gender, adjective agreement, finite ↔ infinitive/supine verb forms, and pronoun case. In DaLAJ-GED, 91% of real single-word morphology errors are of this kind.
- **Preposition swap:** a swap among the 12 most frequent SALDO prepositions.
- **Split compound:** a noun written as two words, used only when both halves are SALDO entries.
- **Word deletion** and **adjacent-word swap:** the ScaLA method.

## Repository layout

```
predict.py            required interface: JSONL in -> scores out
evaluate.py           official evaluation script (unchanged)
evaluate_model.py     toy test + DaLAJ-GED test (incl. per-error-category AUC)
build_data.py         builds the training set
publish.py            uploads the dataset / a model with its card (hub/) to the Hugging Face Hub
train.py              fine-tuning (BCE on graded targets, best checkpoint by DaLAJ dev Spearman)
run_experiments.sh    every experiment in the paper
swegram/              config, data loaders, SALDO lexicon, corruptions, model loading/scoring
paper/paper.pdf       the paper
data/                 assignment toy data
```

## Sources and licences

| Resource | Licence | Citation |
|---|---|---|
| DaLAJ-GED (Superlim) | CC-BY-4.0 | Volodina et al. (2023), NLP4CALL; Berdicevskis et al. (2023), EMNLP |
| ScaLA-sv | CC-BY-SA-4.0 | Nielsen (2023), NoDaLiDa |
| SALDO morphology | CC-BY-4.0 | Borin, Forsberg & Lönngren (2013), LRE 47(4) |
| Swedish Wikipedia 2023-11-01 | CC-BY-SA-3.0 | Wikimedia Foundation |
| AI-Sweden-Models/ModernBERT-base/-large | Apache-2.0 | Warner et al. (2024); AI Sweden |
| KBLab/electra-small-swedish-cased-discriminator | not stated on the model card | Clark et al. (2020); KBLab |

Because of the share-alike sources, the published training data is CC-BY-SA-4.0.
