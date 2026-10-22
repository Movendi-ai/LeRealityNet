"""The harnesses this package runs, each with the first sentence of its documentation.

    python -m lrn                  # this list
    python -m lrn.<harness> -h     # one harness's options
"""
from __future__ import annotations

import ast
from pathlib import Path


def summary(doc: str) -> str:
    """The first sentence of a docstring's first paragraph."""
    para = " ".join((doc or "").strip().split("\n\n")[0].split())
    end = para.find(". ")
    return para if end < 0 else para[:end + 1]


def harnesses() -> list[tuple[str, str]]:
    """(module, the first sentence of its docstring) for every module of lrn with a main()."""
    out = []
    for f in sorted(Path(__file__).parent.glob("*.py")):
        tree = ast.parse(f.read_text())
        runnable = any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body)
        if runnable and not f.stem.startswith("_"):
            out.append((f.stem, summary(ast.get_docstring(tree))))
    return out


def main() -> None:
    rows = harnesses()
    print(__doc__.strip().splitlines()[0] + "\n")
    w = max(len(m) for m, _ in rows)
    for m, d in rows:
        print(f"  python -m lrn.{m:<{w}}  {d}")
    print("\nThe README's Quickstart says where to start; docs/README.md indexes the results.")


if __name__ == "__main__":
    main()
