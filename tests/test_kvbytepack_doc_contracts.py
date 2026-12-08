"""Mechanized codec, ROI, layout, and .trae exclusion contracts for kvbytepack."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_zero_trae_boilerplate() -> None:
    trae = [p for p in REPO_ROOT.rglob(".trae*") if ".git" not in p.parts]
    assert trae == [], f"Forbidden .trae boilerplate: {trae}"


def test_kvbytepack_core_layout_and_codec_modules() -> None:
    pkg = REPO_ROOT / "kvbytepack"
    required = ("__init__.py", "cli.py", "codec.py", "formats.py", "roi.py", "tensor.py", "adapters.py")
    for rel in required:
        p = pkg / rel
        assert p.is_file(), f"Missing kvbytepack module: {rel}"
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import kvbytepack  # noqa: F401


def test_case_studies_and_reproduce_docs_preserved() -> None:
    assert (REPO_ROOT / "docs" / "case-studies" / "real-world-cache-bugs.md").is_file()
    assert (REPO_ROOT / "docs" / "reproduce.md").is_file()
