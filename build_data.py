"""Build the training set: human-labelled data + mechanically corrupted clean text.

    python build_data.py                 # writes data/build/train.jsonl and data/build/stats.json

Everything is seeded, so the same command always produces the same file.
"""
import argparse
import json
import random
from collections import Counter

from swegram import sources
from swegram.config import BUILD_DIR, DATA_DIR, SEED
from swegram.corruptions import Resources, corrupt, to_words
from swegram.saldo import load_saldo

# Number of errors per corrupted text: mostly one, sometimes two or three.
K_WEIGHTS = {1: 0.5, 2: 0.3, 3: 0.2}
N_PREPOSITIONS = 12
MIN_SWEDISH_SHARE = 0.85  # share of lower-case words that must be SALDO words (filters English titles etc.)


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def is_swedish(text: str, lex) -> bool:
    words = [w.core for w in to_words(text) if w.core.isalpha() and w.core.islower()]
    return bool(words) and sum(bool(lex.pos_of(w)) for w in words) >= MIN_SWEDISH_SHARE * len(words)


def preposition_confusion_set(texts: list[str], lex) -> list[str]:
    """The most frequent words in the corpus that SALDO lists as prepositions."""
    counts = Counter(w.core.lower() for t in texts for w in to_words(t) if "pp" in lex.pos_of(w.core))
    return [w for w, _ in counts.most_common(N_PREPOSITIONS)]


def corrupted_copy(clean: dict, rng: random.Random, res: Resources, source: str) -> dict | None:
    k = rng.choices(list(K_WEIGHTS), weights=list(K_WEIGHTS.values()))[0]
    text, edits = corrupt(clean["text"], k, rng, res)
    if not edits or norm(text) == norm(clean["text"]):
        return None
    return sources.record(text, len(edits), source, clean["group"], edits=edits)


def remove_leaks_and_conflicts(rows: list[dict], held_out: set[str]) -> list[dict]:
    """Drop texts that appear in an evaluation set, and texts that occur with both labels."""
    labels = {}
    for r in rows:
        labels.setdefault(norm(r["text"]), set()).add(r["label"])
    seen, kept = set(), []
    for r in rows:
        key = norm(r["text"])
        if key in held_out or len(labels[key]) > 1 or key in seen:
            continue
        seen.add(key)
        kept.append(r)
    return kept


def check(rows: list[dict], held_out: set[str]) -> None:
    """Sanity checks reported in the paper; any failure stops the build."""
    for r in rows:
        assert r["text"].strip() and 0 <= r["score"] <= 1, r
        assert norm(r["text"]) not in held_out, f"leak: {r['text']}"
        assert (r["label"] == "good") == (r["n_errors"] == 0), r
        if r["source"].startswith("synthetic"):
            assert r["label"] == "good" or len(r["edits"]) == r["n_errors"], r


def stats(rows: list[dict]) -> dict:
    return {
        "total": len(rows),
        "by_source_label": dict(Counter(f"{r['source']}/{r['label']}" for r in rows)),
        "by_n_errors": dict(Counter(r["n_errors"] for r in rows)),
        "edit_rules": dict(Counter(e["rule"] for r in rows if r["source"].startswith("synthetic")
                                   for e in r["edits"] or [])),
        "mean_words": round(sum(len(r["text"].split()) for r in rows) / len(rows), 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-wiki", type=int, default=30000, help="clean Wikipedia passages (each also corrupted)")
    parser.add_argument("--n-dalaj-corrupt", type=int, default=10000, help="correct DaLAJ sentences to corrupt")
    parser.add_argument("--drop-punctuation-errors", action="store_true",
                        help="drop DaLAJ sentences whose only error is punctuation")
    args = parser.parse_args()
    rng = random.Random(SEED)

    print("Loading sources")
    lex = load_saldo()
    dalaj = sources.load_dalaj("train", args.drop_punctuation_errors)
    scala = sources.load_scala()
    wiki = [sources.record(t, 0, "synthetic-wiki", f"wiki-{i}")
            for i, t in enumerate(sources.wiki_passages(args.n_wiki, rng, keep=lambda t: is_swedish(t, lex)))]
    res = Resources(lex, preposition_confusion_set([r["text"] for r in wiki], lex))
    print(f"Preposition confusion set: {res.prepositions}")

    print("Corrupting clean text")
    synthetic = [c for r in wiki if (c := corrupted_copy(r, rng, res, "synthetic-wiki"))]
    dalaj_good = [r for r in dalaj if r["label"] == "good"]
    for r in rng.sample(dalaj_good, min(args.n_dalaj_corrupt, len(dalaj_good))):
        if c := corrupted_copy(r, rng, res, "synthetic-dalaj"):
            synthetic.append(c)

    # Evaluation sets that must never be trained on: DaLAJ dev/test and the toy data.
    held_out = {norm(r["text"]) for split in ("dev", "test") for r in sources.load_dalaj(split)}
    held_out |= {norm(json.loads(l)["text"]) for f in ("train.jsonl", "test.jsonl")
                 for l in open(DATA_DIR / f, encoding="utf-8")}
    rows = remove_leaks_and_conflicts(dalaj + scala + wiki + synthetic, held_out)
    check(rows, held_out)
    rng.shuffle(rows)

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    with open(BUILD_DIR / "train.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": i, **r}, ensure_ascii=False) + "\n")
    summary = {"args": vars(args), "seed": SEED, "prepositions": res.prepositions, **stats(rows)}
    (BUILD_DIR / "stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
