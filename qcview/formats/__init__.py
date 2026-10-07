"""File-format readers.

Every reader is a function ``parse(text, name) -> Document`` registered with ``@reader``.
``load`` scores all readers on the file name and the first part of the text, then tries
them from best to worst until one succeeds.

Scoring convention for ``detect(head, name)``:
    100  an unambiguous program banner ("Entering Gaussian System", "O   R   C   A", ...)
     50  a strong content pattern without a banner (e.g. "@<TRIPOS>MOLECULE")
     20  a weak pattern
      0  no opinion
A matching file extension adds 10, so for banner-less formats the extension decides.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from typing import Callable

from ..model import Document

HEAD_CHARS = 200_000


@dataclass
class Reader:
    key: str
    label: str
    extensions: tuple
    parse: Callable
    detect: Callable | None = None


READERS: list = []


def reader(key, label, extensions=(), detect=None):
    """Decorator registering ``fn(text, name) -> Document``."""
    def deco(fn):
        READERS.append(Reader(key, label, tuple(e.lower() for e in extensions), fn, detect))
        return fn
    return deco


# modules are imported for their @reader side effects; each holds one program or format family
_MODULES = [
    "orca", "xyz", "gaussian", "gamess", "nwchem", "qchem", "psi4", "molpro", "turbomole",
    "dalton", "cfour", "jaguar", "adf", "molcas", "xtb", "mopac", "spartan", "priroda",
    "gamessuk", "vasp", "espresso", "crystal", "molden", "mdl", "pdb", "cif", "misc",
]
_loaded = False


def _ensure_loaded():
    global _loaded
    if _loaded:
        return
    for mod in _MODULES:
        try:
            importlib.import_module(f"{__name__}.{mod}")
        except ModuleNotFoundError as exc:
            if exc.name != f"{__name__}.{mod}":
                raise
    _loaded = True


def candidates(name, text):
    """Readers ordered by score (best first), only those with a positive score."""
    _ensure_loaded()
    head = text[:HEAD_CHARS]
    ext = os.path.splitext(name)[1].lower()
    scored = []
    for order, r in enumerate(READERS):
        score = r.detect(head, name) if r.detect else 0
        if ext and ext in r.extensions:
            score += 10
        if score > 0:
            scored.append((-score, order, r))
    scored.sort(key=lambda s: s[:2])
    return [r for _, _, r in scored]


def load(name, text) -> Document:
    """Parse ``text`` (the contents of file ``name``) with the best matching reader."""
    tried = candidates(name, text)
    if not tried:
        raise ValueError("unrecognised file format")
    first_error = None
    for r in tried:
        try:
            doc = r.parse(text, name)
        except ValueError as exc:
            first_error = first_error or exc
            continue
        doc.format = doc.format or r.key
        return doc
    raise first_error


def load_path(path) -> Document:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return load(os.path.basename(path), fh.read())


def supported():
    """(key, label, extensions) of every registered reader."""
    _ensure_loaded()
    return [(r.key, r.label, r.extensions) for r in READERS]
