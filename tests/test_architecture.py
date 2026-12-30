"""Architecture invariant tests enforcing AGENTS.md rules."""

from __future__ import annotations

from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "smartcart"


def test_src_never_imports_streamlit():
    """Core library code must remain UI-free and independently testable."""
    offenders: list[str] = []
    for py_file in SRC_DIR.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        for line_no, line in enumerate(content.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith(("import streamlit", "from streamlit")):
                offenders.append(f"{py_file.name}:{line_no}: {stripped}")
    assert not offenders, f"src/smartcart must never import streamlit: {offenders}"
