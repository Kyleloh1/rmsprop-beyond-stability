"""Reader for ``paper_map.toml``, which maps each figure and table of the paper to its script.

Figures also name the script output and the paper asset, a path below the manuscript's
``figures/`` folder and below ``reference/paper_figures/``.
"""

import tomllib
from dataclasses import dataclass

from .errors import require


@dataclass(frozen=True)
class PaperFigure:

    number: str  # '1'..'16' (main text) or 'SM1'..'SM17' (supplement)
    label: str  # LaTeX label
    script: str  # SCRIPT_ID of the producing script
    output: str  # file name in the script's figures/ folder
    asset: str  # path below the manuscript's figures/ folder


@dataclass(frozen=True)
class PaperTable:

    number: str  # '1' or 'SM1'..'SM10'
    label: str
    scripts: tuple  # ids of the scripts whose receipts check the table's values


@dataclass(frozen=True)
class PaperMap:
    """The parsed paper map, figures and tables in paper order."""

    manuscript: dict
    figures: tuple
    tables: tuple

    def script_ids(self):
        """Every script named by a figure or table, in order of first mention."""
        ids = []
        for entry in self.figures:
            if entry.script not in ids:
                ids.append(entry.script)
        for entry in self.tables:
            for script in entry.scripts:
                if script not in ids:
                    ids.append(script)
        return ids

    def label_of(self, script_id):
        """Paper numbers ('Fig. 3', 'Table SM2', ...) that a script produces or checks."""
        labels = [f"Fig. {f.number}" for f in self.figures if f.script == script_id]
        labels += [f"Table {t.number}" for t in self.tables if script_id in t.scripts]
        return labels


def load_paper_map(paths):
    """Read ``paper_map.toml`` at the repository root; numbers must be unique among figures and among tables."""
    data = tomllib.loads((paths.root / "paper_map.toml").read_text())
    figures = tuple(PaperFigure(**entry) for entry in data.get("figure", []))
    tables = tuple(PaperTable(number=t["number"], label=t["label"], scripts=tuple(t["scripts"]))
                   for t in data.get("table", []))
    for kind, entries in (("figure", figures), ("table", tables)):
        numbers = [e.number for e in entries]
        require(len(numbers) == len(set(numbers)), "rmsprop_dynamics:paper_map:DuplicateNumber",
                f"duplicate {kind} numbers in paper_map.toml")
    return PaperMap(manuscript=dict(data.get("manuscript", {})), figures=figures, tables=tables)
