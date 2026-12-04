"""SALDO morphology lexicon (Borin et al. 2013, Språkbanken, CC BY 4.0).

The lexicon lists every inflected form of ~130k Swedish lemmas together with a
morphosyntactic tag ("msd"), e.g. lemma "bil" (noun) -> "bilen" = "sg def nom".
We only need two lookups, both purely mechanical:

* which (lemma, tag) readings a written word has, and
* which written form a lemma has for a given tag.
"""
from __future__ import annotations

import pickle
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from .config import CACHE_DIR, SALDO_URL

# Word classes we use: noun, adjective, verb, pronoun, article, preposition.
KEEP_POS = {"nn", "av", "vb", "pn", "al", "pp"}
COMPOUND_PART_TAGS = {"ci", "cm", "c"}  # forms used as the first part of a compound
SKIP_TAGS = {"sms"}  # truncated forms used in coordination ("ziqqurat- och ..."), never standalone


@dataclass
class Saldo:
    pos: list[str] = field(default_factory=list)  # entry id -> part of speech
    forms: list[dict[str, list[str]]] = field(default_factory=list)  # entry id -> tag -> forms
    readings: dict[str, list[tuple[int, str]]] = field(default_factory=dict)  # form -> [(entry, tag)]
    compound_initial: set[str] = field(default_factory=set)  # forms usable as first compound part
    all_pos: dict[str, str] = field(default_factory=dict)  # form -> space-joined POS over *all* word classes

    def lookup(self, word: str) -> list[tuple[int, str]]:
        return self.readings.get(word.lower(), [])

    def pos_of(self, word: str) -> set[str]:
        """Every part of speech the word can have (all word classes, not only KEEP_POS)."""
        return set(self.all_pos.get(word.lower(), "").split())


def _parse(xml_path) -> Saldo:
    lex = Saldo()
    all_pos: dict[str, set[str]] = {}
    pos, forms = None, None
    for _, el in ET.iterparse(xml_path, events=("end",)):
        if el.tag == "FormRepresentation":
            pos = {f.get("att"): f.get("val") for f in el.findall("feat")}.get("partOfSpeech")
            forms = {}
        elif el.tag == "WordForm":
            feats = {f.get("att"): f.get("val") for f in el.findall("feat")}
            form, tag = feats["writtenForm"].lower(), feats["msd"]
            if tag not in COMPOUND_PART_TAGS | SKIP_TAGS and not pos.endswith("m"):  # "-m" = multiword expression
                all_pos.setdefault(form, set()).add(pos)
            if pos not in KEEP_POS:
                continue
            if tag in COMPOUND_PART_TAGS:
                lex.compound_initial.add(form.rstrip("-"))
            elif tag not in SKIP_TAGS and " " not in form and "-" not in form:
                forms.setdefault(tag, []).append(form)
        elif el.tag == "LexicalEntry":
            if pos in KEEP_POS and forms:
                entry = len(lex.pos)
                lex.pos.append(pos)
                lex.forms.append(forms)
                for tag, fs in forms.items():
                    for f in fs:
                        lex.readings.setdefault(f, []).append((entry, tag))
            el.clear()
    lex.all_pos = {form: " ".join(sorted(p)) for form, p in all_pos.items()}
    return lex


def load_saldo() -> Saldo:
    """Download saldom.xml once, parse it, and cache the compact index as a pickle."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pkl, xml = CACHE_DIR / "saldo.pkl", CACHE_DIR / "saldom.xml"
    if pkl.exists():
        with open(pkl, "rb") as f:
            return pickle.load(f)
    if not xml.exists():
        print(f"Downloading SALDO morphology from {SALDO_URL} (~250 MB)")
        urllib.request.urlretrieve(SALDO_URL, xml)
    lex = _parse(xml)
    with open(pkl, "wb") as f:
        pickle.dump(lex, f)
    return lex
