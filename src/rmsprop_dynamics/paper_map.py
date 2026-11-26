"""Reader for ``paper_map.toml``, the map from the manuscript to the workflows.

The file lists every figure and table of the submitted manuscript with the
workflow that produces it. Figures also name the workflow output and the
manuscript asset (the path below the manuscript's ``figures/`` folder, which
is also the path below ``reference/paper_figures/``).
"""

import tomllib
from dataclasses import dataclass

from .errors import require


@dataclass(frozen=True)
class PaperFigure:
    """One figure of the manuscript.

    Fields
    ------
    number   : '1'..'16' (main text) or 'SM1'..'SM17' (supplement)
    label    : LaTeX label
    workflow : WORKFLOW_ID of the producing workflow
    output   : file name in the workflow's figures/ folder
    asset    : path below the manuscript's figures/ folder
    """

    number: str
    label: str
    workflow: str
    output: str
    asset: str


@dataclass(frozen=True)
class PaperTable:
    """One table of the manuscript.

    Fields
    ------
    number    : '1' or 'SM1'..'SM10'
    label     : LaTeX label
    workflows : WORKFLOW_IDs whose receipts check the table's values
    """

    number: str
    label: str
    workflows: tuple


@dataclass(frozen=True)
class PaperMap:
    """The parsed paper map.

    Fields
    ------
    manuscript : dict (title, authors, version)
    figures    : tuple of PaperFigure, in manuscript order
    tables     : tuple of PaperTable, in manuscript order
    """

    manuscript: dict
    figures: tuple
    tables: tuple

    def workflow_ids(self):
        """Every workflow named by a figure or table, in first-mention order.

        Inputs
        ------
        none

        Outputs
        -------
        list of str
        """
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
        """Manuscript numbers ('Fig. 3', 'Table SM2', ...) that a workflow produces or checks.

        Inputs
        ------
        workflow_id : str

        Outputs
        -------
        list of str
        """
        labels = [f"Fig. {f.number}" for f in self.figures if f.workflow == workflow_id]
        labels += [f"Table {t.number}" for t in self.tables if workflow_id in t.workflows]
        return labels


def load_paper_map(paths):
    """Read and validate ``paper_map.toml`` at the repository root.

    Inputs
    ------
    paths : ProjectPaths

    Outputs
    -------
    PaperMap. Numbers must be unique within figures and within tables.
    """
    data = tomllib.loads((paths.root / "paper_map.toml").read_text())
    figures = tuple(PaperFigure(**entry) for entry in data.get("figure", []))
    tables = tuple(PaperTable(number=t["number"], label=t["label"], workflows=tuple(t["workflows"]))
                   for t in data.get("table", []))
    for kind, entries in (("figure", figures), ("table", tables)):
        numbers = [e.number for e in entries]
        require(len(numbers) == len(set(numbers)), "rmsprop_dynamics:paper_map:DuplicateNumber",
                f"duplicate {kind} numbers in paper_map.toml")
    return PaperMap(manuscript=dict(data.get("manuscript", {})), figures=figures, tables=tables)
