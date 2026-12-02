"""The documentation rule of docs/DEVELOPER_GUIDE.md: short docstrings, no in-house labels or banners."""

import ast
import io
import re
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted(p for d in ("src", "scripts", "explore", "maintainers") for p in (ROOT / d).rglob("*.py")) + [
    ROOT / "reproduce.py"]
MODULE_LIMIT = 30
DEFINITION_LIMIT = 15
FORBIDDEN = re.compile(r"REPRODUCIBLE_FLOATING_POINT|NUMERICAL_DIAGNOSTIC|INTERVAL_VALIDATED|Not claimed|main\.tex|"
                       r"\b(?:eq|fig|sec|tab|label|thm|lem|app):[A-Za-z]|^\s*#\s*[-=]{4,}")


def _docstrings(tree):
    """Yield (node, text) for every module, function and class, and for every bare string in the tree.

    The text is None where there is no docstring.
    """
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)):
            yield node, ast.get_docstring(node, clean=False)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            yield node, None if node.value.value.strip() == "" else node.value.value  # bare strings, e.g. after a constant


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_docstrings_are_short(path):
    """No docstring is longer than its limit, and every module and public top-level function has one.

    Classes, methods and private functions have docstrings too (docs/DEVELOPER_GUIDE.md), but only
    their length is checked here.
    """
    tree = ast.parse(path.read_text())
    problems = []
    for node, doc in _docstrings(tree):
        name = getattr(node, "name", "module")
        if isinstance(node, ast.Expr):
            continue
        if doc is None:
            if isinstance(node, ast.Module) or (isinstance(node, ast.FunctionDef) and node in tree.body
                                                and not node.name.startswith("_")):
                problems.append(f"{name}: no docstring")
            continue
        limit = MODULE_LIMIT if isinstance(node, ast.Module) else DEFINITION_LIMIT
        if len(doc.strip().splitlines()) > limit:
            problems.append(f"{name}: docstring longer than {limit} lines")
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_in_house_labels_or_banners(path):
    """Docstrings and comments cite the paper, not its LaTeX source, and have no divider banners."""
    text = path.read_text()
    pieces = [doc for _, doc in _docstrings(ast.parse(text)) if doc]
    pieces += [t.string for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type == tokenize.COMMENT]
    bad = [line.strip() for piece in pieces for line in piece.splitlines() if FORBIDDEN.search(line)]
    assert not bad, "\n".join(bad[:10])
