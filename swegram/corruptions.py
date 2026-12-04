"""Mechanical, auditable corruptions that turn a clean Swedish text into an ungrammatical one.

No rule relies on hand-written Swedish grammar judgements. Each one is either a
language-agnostic operation from the ScaLA benchmark (Nielsen 2023: swap two
neighbouring words, delete a word) or a lookup in the SALDO lexicon ("replace a
word with *another form of the same lemma*", "split a compound into two lexicon
words"). Every rule corresponds to an error category in the assignment's
annotated toy data (field `error` in data/train.jsonl), named in the comments.

Each corruption mutates a list of `Word`s in place and returns an edit record
(or None if it found nowhere to apply). Words already touched by an earlier edit
are never edited twice, so k successful edits = k errors.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

from .saldo import Saldo

# (rule name, part of speech, source tag -> target tag). Toy-data error category in comments.
INFLECTION_RULES = [
    # "wrong definite/indefinite form" (sjön -> sjö)
    ("noun_definiteness", "nn", "sg indef nom", "sg def nom"),
    ("noun_definiteness", "nn", "sg def nom", "sg indef nom"),
    ("noun_definiteness", "nn", "pl indef nom", "pl def nom"),
    ("noun_definiteness", "nn", "pl def nom", "pl indef nom"),
    # "wrong grammatical gender" (en guldmedalj -> ett guldmedalj)
    ("article_gender", "al", "sg u indef", "sg n indef"),
    ("article_gender", "al", "sg n indef", "sg u indef"),
    # "agreement error" (kallt -> kall)
    ("adjective_agreement", "av", "pos indef sg u nom", "pos indef sg n nom"),
    ("adjective_agreement", "av", "pos indef sg n nom", "pos indef sg u nom"),
    ("adjective_agreement", "av", "pos indef sg u nom", "pos indef pl nom"),
    ("adjective_agreement", "av", "pos indef pl nom", "pos indef sg u nom"),
    # "wrong verb form" (har anställt -> har anställde). Tense-only swaps are excluded
    # because the result is often still grammatical.
    ("verb_form", "vb", "sup aktiv", "pret ind aktiv"),
    ("verb_form", "vb", "pret ind aktiv", "sup aktiv"),
    ("verb_form", "vb", "inf aktiv", "pres ind aktiv"),
    ("verb_form", "vb", "pres ind aktiv", "inf aktiv"),
    # "subject form needed" (Jag och min syster -> Mig och min syster)
    ("pronoun_case", "pn", "nom", "ack"),
    ("pronoun_case", "pn", "ack", "nom"),
]

# Deleting a word of these classes almost always leaves an incomplete sentence; adverbs,
# adjectives, conjunctions etc. are excluded because their removal often stays grammatical.
# Articles are excluded too: "Den gamla bron" -> "Gamla bron" is still grammatical.
DELETABLE_POS = {"nn", "vb", "pp", "pn"}

# Closed word classes. A word that can belong to one of them (e.g. "i" = preposition, or the
# letter i as a noun) is only inflected by rules for that class, so we never produce forms of
# a rare reading such as "i:na" or "enen" (the noun "en" = juniper).
CLOSED_POS = {"pp", "al", "pn", "kn", "sn", "ab", "nl", "in"}

_WORD_RE = re.compile(r"^(\W*)(.*?)(\W*)$")


@dataclass
class Word:
    prefix: str  # leading punctuation, e.g. "("
    core: str  # the word itself
    suffix: str  # trailing punctuation, e.g. ","
    touched: bool = False

    @property
    def plain(self) -> bool:
        """A purely alphabetic word with no punctuation attached."""
        return not self.prefix and not self.suffix and self.core.isalpha()

    def __str__(self) -> str:
        return self.prefix + self.core + self.suffix


@dataclass
class Resources:
    lex: Saldo
    prepositions: list[str]  # confusion set: most frequent SALDO prepositions in the corpus


def to_words(text: str) -> list[Word]:
    return [Word(*_WORD_RE.match(tok).groups()) for tok in text.split()]


def to_text(words: list[Word]) -> str:
    return " ".join(str(w) for w in words)


def match_case(new: str, old: str) -> str:
    return new[:1].upper() + new[1:] if old[:1].isupper() else new


def _editable(words: list[Word], i: int) -> bool:
    """Untouched alphabetic word that is not a mid-sentence capitalised (likely proper) name."""
    w = words[i]
    return not w.touched and w.core.isalpha() and (i == 0 or not w.core[:1].isupper())


def _rare_reading(pos: str, word_pos: set[str]) -> bool:
    """True if `pos` is probably not the intended reading of a word that can have classes `word_pos`."""
    if "al" in word_pos and pos != "al":
        return True  # "en" is the article, not the object form of the pronoun "man"
    if word_pos & CLOSED_POS and pos not in CLOSED_POS:
        return True  # "i" is a preposition, not the noun "i" (the letter)
    return pos == "nn" and bool(word_pos & {"av", "vb"})  # "ny" is an adjective, not the noun "ny" (new moon)


def inflection_swap(words: list[Word], rng: random.Random, res: Resources) -> dict | None:
    """Replace a word by another inflected form of the same SALDO lemma."""
    candidates = []
    for i in range(len(words)):
        if not _editable(words, i):
            continue
        core = words[i].core.lower()
        readings = res.lex.lookup(core)
        tags_of_word = {tag for _, tag in readings}
        word_pos = res.lex.pos_of(core)
        for entry, tag in readings:
            for rule, pos, src, tgt in INFLECTION_RULES:
                if res.lex.pos[entry] != pos or tag != src or tgt in tags_of_word or _rare_reading(pos, word_pos):
                    continue  # also skips words that could already be read with the target tag
                new = res.lex.forms[entry].get(tgt, [None])[0]
                if new and new.isalpha() and new != core and new not in res.lex.forms[entry].get(src, []):
                    candidates.append((i, rule, new))
    if not candidates:
        return None
    i, rule, new = rng.choice(sorted(set(candidates)))
    before = words[i].core
    words[i].core, words[i].touched = match_case(new, before), True
    return {"type": "inflection", "rule": rule, "before": before, "after": words[i].core}


def split_compound(words: list[Word], rng: random.Random, res: Resources) -> dict | None:
    """Write a compound as two words when both halves are SALDO words (särskrivning).

    Toy-data category: "compound written as two words" (vinterjacka -> vinter jacka).
    """
    candidates = []
    for i in range(len(words)):
        core = words[i].core
        if not _editable(words, i) or len(core) < 8:
            continue  # productive compounds are mostly not listed in SALDO, so only the halves are checked
        low = core.lower()
        for j in range(3, len(low) - 3):  # both halves at least 3 / 4 characters
            head, tail = low[:j], low[j:]
            if head in res.lex.compound_initial and "nn" in res.lex.pos_of(tail):
                candidates.append((i, j))
    if not candidates:
        return None
    i, j = rng.choice(candidates)
    w = words[i]
    before, head, tail = w.core, w.core[:j], w.core[j:]
    words[i:i + 1] = [Word(w.prefix, head, "", True), Word("", tail, w.suffix, True)]
    return {"type": "split_compound", "rule": "split_compound", "before": before, "after": f"{head} {tail}"}


def delete_word(words: list[Word], rng: random.Random, res: Resources) -> dict | None:
    """Delete one noun, verb, preposition, article or pronoun (ScaLA-style deletion)."""
    candidates = [
        i for i in range(len(words))
        if _editable(words, i) and words[i].plain
        and (pos := res.lex.pos_of(words[i].core)) and pos <= DELETABLE_POS
    ]
    if len(words) < 4 or not candidates:
        return None
    i = rng.choice(candidates)
    before = words.pop(i).core
    if i == 0 and before[:1].isupper():
        words[0].core = match_case(words[0].core, before)
    return {"type": "delete", "rule": "delete_word", "before": before, "after": ""}


def swap_adjacent(words: list[Word], rng: random.Random, res: Resources) -> dict | None:
    """Swap two neighbouring words (ScaLA-style 'flip neighbours'; toy category: word order / V2)."""
    candidates = [
        i for i in range(len(words) - 1)
        if _editable(words, i) and _editable(words, i + 1)
        and not words[i].suffix and not words[i + 1].prefix
        and words[i].core.lower() != words[i + 1].core.lower()
    ]
    if not candidates:
        return None
    i = rng.choice(candidates)
    before = f"{words[i].core} {words[i + 1].core}"
    a, b = words[i].core, words[i + 1].core
    if i == 0 and a[:1].isupper() and b[:1].islower():  # keep sentence-initial capital in place
        a, b = a[0].lower() + a[1:], b[0].upper() + b[1:]
    words[i].core, words[i + 1].core = b, a
    words[i].touched = words[i + 1].touched = True
    return {"type": "swap", "rule": "swap_adjacent", "before": before, "after": f"{b} {a}"}


def swap_preposition(words: list[Word], rng: random.Random, res: Resources) -> dict | None:
    """Replace a preposition by another frequent one (toy category: wrong preposition, på -> i)."""
    candidates = [i for i in range(len(words)) if _editable(words, i) and words[i].core.lower() in res.prepositions]
    if not candidates:
        return None
    i = rng.choice(candidates)
    before = words[i].core
    new = rng.choice([p for p in res.prepositions if p != before.lower()])
    words[i].core, words[i].touched = match_case(new, before), True
    return {"type": "preposition", "rule": "swap_preposition", "before": before, "after": words[i].core}


# Sampling weights per corruption type (inflection errors are the most common learner error).
CORRUPTIONS = {
    inflection_swap: 0.35,
    swap_preposition: 0.20,
    split_compound: 0.15,
    delete_word: 0.15,
    swap_adjacent: 0.15,
}


def corrupt(text: str, k: int, rng: random.Random, res: Resources) -> tuple[str, list[dict]]:
    """Apply up to k corruptions to `text`; returns the new text and one edit record per error."""
    words = to_words(text)
    edits = []
    for _ in range(k):
        order = rng.choices(list(CORRUPTIONS), weights=list(CORRUPTIONS.values()), k=len(CORRUPTIONS))
        for fn in dict.fromkeys(order + list(CORRUPTIONS)):  # weighted first choice, then fall back to the rest
            if (edit := fn(words, rng, res)) is not None:
                edits.append(edit)
                break
    return to_text(words), edits
