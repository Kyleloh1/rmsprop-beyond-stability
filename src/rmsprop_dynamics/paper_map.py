"""Reader for ``paper_map.toml``, which maps each figure and table of the paper to its workflow.

Figures also name the workflow output and the paper asset, a path below the manuscript's
``figures/`` folder and below ``reference/paper_figures/``.
"""

import tomllib
from dataclasses import dataclass

from .errors import require


@dataclass(frozen=True)
class PaperFigure:
    """One figure of the paper."""

    number: str  # '1'..'16' (main text) or 'SM1'..'SM17' (supplement)
    label: str  # LaTeX label
    workflow: str  # WORKFLOW_ID of the producing workflow
    output: str  # file name in the workflow's figures/ folder
    asset: str  # path below the manuscript's figures/ folder


@dataclass(frozen=True)
class PaperTable:
    """One table of the paper."""

    number: str  # '1' or 'SM1'..'SM10'
    label: str
    workflows: tuple  # WORKFLOW_IDs whose receipts check the table's values


@dataclass(frozen=True)
class PaperMap:
    """The parsed paper map, figures and tables in paper order."""

    manuscript: dict
    figures: tuple
    tables: tuple

    def workflow_ids(self):
        """Every workflow named by a figure or table, in order of first mention."""
        ids = []
        for entry in self.figures:
            if entry.workflow not in ids:
                ids.append(entry.workflow)
        for entry in self.tables:
            for workflow in entry.workflows:
                if workflow not in ids:
                    ids.append(workflow)
        return ids

    def label_of(self, workflow_id):
        """Paper numbers ('Fig. 3', 'Table SM2', ...) that a workflow produces or checks."""
        labels = [f"Fig. {f.number}" for f in self.figures if f.workflow == workflow_id]
        labels += [f"Table {t.number}" for t in self.tables if workflow_id in t.workflows]
        return labels


def load_paper_map(paths):
    """Read ``paper_map.toml`` at the repository root; numbers must be unique among figures and among tables."""
    data = tomllib.loads((paths.root / "paper_map.toml").read_text())
    figures = tuple(PaperFigure(**entry) for entry in data.get("figure", []))
    tables = tuple(PaperTable(number=t["number"], label=t["label"], workflows=tuple(t["workflows"]))
                   for t in data.get("table", []))
    for kind, entries in (("figure", figures), ("table", tables)):
        numbers = [e.number for e in entries]
        require(len(numbers) == len(set(numbers)), "rmsprop_dynamics:paper_map:DuplicateNumber",
                f"duplicate {kind} numbers in paper_map.toml")
    return PaperMap(manuscript=dict(data.get("manuscript", {})), figures=figures, tables=tables)
