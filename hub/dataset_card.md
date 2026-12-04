---
language:
- sv
license: cc-by-sa-4.0
task_categories:
- text-classification
pretty_name: Swedish grammaticality training data
size_categories:
- 100K<n<1M
---

# Swedish grammaticality training data

This is the training set of a model that scores Swedish text for grammatical correctness, on a scale from 0 (poor) to 1 (good). It has 111,365 texts. About half are correct and half contain 1–3 errors. Every label comes either from a published human annotation or from a mechanical edit checked against the SALDO lexicon. Every synthetic error is logged.

Code and paper: [github.com/zombi170/swedish-grammaticality](https://github.com/zombi170/swedish-grammaticality) · Model: [zombi170/swedish-grammaticality](https://huggingface.co/zombi170/swedish-grammaticality)

## Fields

| Field | Meaning |
|---|---|
| `text` | Swedish text (1–3 sentences) |
| `score` | training target: 0.95 if correct; 0.45 / 0.25 / 0.10 for 1 / 2 / ≥3 errors |
| `label` | `good` or `poor` |
| `n_errors` | number of errors (DaLAJ: number of annotated error categories; synthetic: number of edits) |
| `source` | `dalaj`, `scala`, `synthetic-wiki` or `synthetic-dalaj` |
| `group` | ID of the original text; a correct text and its corrupted copy share it |
| `error_categories` | DaLAJ-GED error categories (`L` lexical, `M` morphology, `S` syntax, `O` orthography, `P` punctuation) |
| `edits` | synthetic edits as `{type, rule, before, after}` (ScaLA rows only state the type) |

## Sources

| `source` | Correct | Incorrect | Origin |
|---|---|---|---|
| `dalaj` | 16,788 | 17,294 | [DaLAJ-GED](https://huggingface.co/datasets/sbx/superlim-2) train split: learner sentences annotated by linguists |
| `scala` | 3,722 | 3,723 | [ScaLA-sv](https://huggingface.co/datasets/mteb/multilingual-scala-classification): treebank sentences, and copies with two adjacent words swapped or one word deleted |
| `synthetic-wiki` | 29,935 | 29,993 | passages of 1–3 sentences from [Swedish Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (20231101.sv), kept as they are and also corrupted |
| `synthetic-dalaj` | – | 9,910 | correct DaLAJ-GED train sentences, corrupted |

**Synthetic edits** (1–3 per text, with probabilities .5/.3/.2). All edits are seeded:

- **Inflection swap** (26,068 edits): the word is replaced by another form of the same [SALDO](https://spraakbanken.gu.se/en/resources/saldom) lemma. This covers noun definiteness, article gender, adjective agreement, verb form and pronoun case.
- **Preposition swap** (12,717): a swap among the 12 most frequent SALDO prepositions.
- **Adjacent-word swap** (11,233) and **word deletion** (11,077): the ScaLA method.
- **Split compound** (6,373): a noun written as two words, used only when both halves are SALDO entries.

Texts that appear in the DaLAJ-GED dev or test splits, or in the assignment's test set, were removed. The file `stats.json` lists all counts.

## Reproduce

```bash
git clone https://github.com/zombi170/swedish-grammaticality && cd swedish-grammaticality && pip install -r requirements.txt
python build_data.py   # writes data/build/train.jsonl, identical to this dataset
```

## Licence and citations

The dataset is CC-BY-SA-4.0, because ScaLA-sv (CC-BY-SA-4.0) and Wikipedia (CC-BY-SA-3.0) are share-alike. DaLAJ-GED and SALDO are CC-BY-4.0. Please cite the original resources:

- Volodina, Mohammed, Berdicevskis, Bouma, Öhman (2023). *DaLAJ-GED – a dataset for Grammatical Error Detection tasks on Swedish.* NLP4CALL.
- Berdicevskis et al. (2023). *Superlim: A Swedish Language Understanding Evaluation Benchmark.* EMNLP.
- Nielsen (2023). *ScandEval: A Benchmark for Scandinavian Natural Language Processing.* NoDaLiDa.
- Borin, Forsberg, Lönngren (2013). *SALDO: a touch of yin to WordNet's yang.* Language Resources and Evaluation 47(4).
