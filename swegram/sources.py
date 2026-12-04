"""Loaders that bring every data source into one record format.

Record fields: text, score (0-1), label ("good"/"poor"), n_errors, source, group, edits.
`group` ties a clean text to its corrupted copy so both always land in the same split.
"""
from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Iterator

import pandas as pd
from huggingface_hub import hf_hub_download

from .config import (CACHE_DIR, DALAJ_FILE, DALAJ_REPO, DATA_DIR, SCALA_FILE, SCALA_REPO, WIKI_FILE,
                     WIKI_REPO, score_for)

HF_CACHE = CACHE_DIR / "hf"


def record(text: str, n_errors: int, source: str, group: str, edits=None, **extra) -> dict:
    return {"text": text, "score": score_for(n_errors), "label": "good" if n_errors == 0 else "poor",
            "n_errors": n_errors, "source": source, "group": group, "edits": edits, **extra}


def _parquet(repo: str, filename: str) -> pd.DataFrame:
    return pd.read_parquet(hf_hub_download(repo, filename, repo_type="dataset", cache_dir=HF_CACHE))


def load_dalaj(split: str, drop_punctuation_only: bool = False) -> list[dict]:
    """DaLAJ-GED (Volodina et al. 2023): human-annotated learner sentences, label 1 = incorrect.

    The number of errors is the number of annotated error categories ("L, S" = lexical + syntactic
    = 2 errors). Each sentence has exactly one corrected span, so this is 1 for most sentences.
    """
    rows = []
    for i, r in _parquet(DALAJ_REPO, DALAJ_FILE.format(split=split)).iterrows():
        categories = [c.strip() for c in r.meta["error_label"].split(",") if c.strip() in {"L", "M", "S", "O", "P"}]
        if r.label == 1 and drop_punctuation_only and categories == ["P"]:
            continue
        n_errors = max(len(categories), 1) if r.label == 1 else 0
        rows.append(record(r.sentence, n_errors, "dalaj", f"dalaj-{split}-{i}", error_categories=categories))
    return rows


def load_scala() -> list[dict]:
    """ScaLA-sv (Nielsen 2023): UD treebank sentences, half corrupted by deleting or swapping words."""
    df = _parquet(SCALA_REPO, SCALA_FILE)
    return [record(r.text, int(r.label == "incorrect"), "scala", f"scala-{i}",
                   edits=None if r.label == "correct" else [{"type": r.corruption_type}])
            for i, r in df.iterrows()]


def load_toy(path=DATA_DIR / "train.jsonl") -> list[dict]:
    """The assignment's toy data; keeps its own graded scores and good/poor groups."""
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return [{"text": r["text"], "score": r["score"], "label": r["label"], "n_errors": None, "source": "toy",
             "group": f"toy-{r['group']}", "edits": r["error"] and [{"type": "toy", "rule": r["error"]}]}
            for r in rows]


# --- Swedish Wikipedia: clean text to corrupt -------------------------------------------------

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÅÄÖ])")
_BAD_CHARS = re.compile(r"[|=\[\]{}<>#*_•→]|https?:|\w\.[A-ZÅÄÖ]")  # markup, links, "word.Word" glitches


def _good_sentence(s: str) -> bool:
    n_words = len(s.split())
    digits = sum(c.isdigit() for c in s)
    return (5 <= n_words <= 40 and s[0].isupper() and s[-1] in ".!?" and not _BAD_CHARS.search(s)
            and digits <= 0.1 * len(s) and s.count("(") == s.count(")") and s.count('"') % 2 == 0)


def wiki_passages(n: int, rng: random.Random, keep: Callable[[str], bool] = lambda s: True,
                  min_article_chars: int = 2000, max_per_article: int = 3) -> Iterator[str]:
    """Yield `n` passages of 1-3 consecutive, well-formed sentences from long Wikipedia articles.

    Long articles only: Swedish Wikipedia is dominated by short bot-generated stubs ("X är en
    insektsart som ..."), which would make the data repetitive. `keep` is an extra filter.
    """
    df = _parquet(WIKI_REPO, WIKI_FILE)
    articles = df.text[df.text.str.len() >= min_article_chars].tolist()
    rng.shuffle(articles)
    produced = 0
    for article in articles:
        taken = 0
        paragraphs = [p.strip() for p in article.split("\n") if len(p.strip()) > 100]
        rng.shuffle(paragraphs)
        for paragraph in paragraphs:
            sentences = _SENT_SPLIT.split(paragraph)
            if not all(_good_sentence(s) for s in sentences):
                continue
            size = rng.randint(1, min(3, len(sentences)))
            start = rng.randint(0, len(sentences) - size)
            passage = " ".join(sentences[start:start + size])
            if not keep(passage):
                continue
            yield passage
            produced, taken = produced + 1, taken + 1
            if produced >= n:
                return
            if taken >= max_per_article:
                break
