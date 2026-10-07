"""Document model shared by every reader and writer."""

from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import Molecule

HARTREE_TO_KCAL = 627.5094740631
HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANGSTROM = 0.529177210903


@dataclass
class Job:
    """One calculation inside a file (multi-step outputs have several)."""
    name: str
    input_lines: list = field(default_factory=list)  # original input text, when the output echoes it
    charge: int | None = None
    mult: int | None = None
    converged: bool = False
    program: str = ""         # family key of the source program, e.g. "orca", "gaussian"
    route: str | None = None  # native method/keyword line (Gaussian route, Q-Chem $rem summary, ...)
    title: str | None = None


# Frame.kind -> label; "{n}" is replaced by Frame.cycle
KIND_LABELS = {
    "opt-cycle": "Opt cycle {n}",
    "final": "Final (stationary point)",
    "input": "Input geometry",
    "scan": "Scan point {n}",
    "irc": "IRC point {n}",
    "md": "MD step {n}",
    "frame": "Frame {n}",
    "geometry": "Geometry",
    "xyz": "Geometry",
}


@dataclass
class Frame:
    molecule: Molecule
    job: int = 0                 # index into Document.jobs
    cycle: int | None = None     # optimisation cycle / scan point / step number
    energy: float | None = None  # Hartree
    kind: str = "geometry"       # see KIND_LABELS
    note: str = ""               # extra detail shown after the label

    def describe(self, jobs) -> str:
        parts = []
        if len(jobs) > 1:
            parts.append(jobs[self.job].name)
        label = KIND_LABELS.get(self.kind, self.kind.replace("-", " ").capitalize())
        if "{n}" in label:
            label = label.replace("{n}", "" if self.cycle is None else str(self.cycle)).strip()
        parts.append(label)
        if self.note:
            parts.append(self.note)
        return " · ".join(parts)


@dataclass
class Document:
    name: str
    frames: list
    jobs: list
    program: str = ""          # display name, e.g. "Gaussian 16 Rev. C.01"
    warnings: list = field(default_factory=list)
    format: str = ""           # key of the reader that produced it
