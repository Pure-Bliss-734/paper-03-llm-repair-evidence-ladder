#!/usr/bin/env python3
"""Run the deterministic, offline manuscript reproduction checks."""

from __future__ import annotations

import subprocess
import shutil
import tempfile
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PAPER = ROOT / "paper"
if not PAPER.is_dir():
    PAPER = ROOT / "payload" / "paper"


def run(*args: str) -> None:
    subprocess.run(args, cwd=ROOT, check=True)


def main() -> int:
    run(sys.executable, str(PAPER / "scripts" / "build_derived.py"), "--check-only")
    with tempfile.TemporaryDirectory(prefix="repair-analysis-") as temporary:
        copy = Path(temporary) / "paper"
        shutil.copytree(PAPER, copy)
        subprocess.run([sys.executable, str(copy / "scripts" / "build_derived.py")],
                       cwd=copy, check=True)
        outputs = [Path("numbers.tex")] + sorted(p.relative_to(PAPER) for p in (PAPER / "tables").glob("*.tex"))
        for relative in outputs:
            if (copy / relative).read_bytes() != (PAPER / relative).read_bytes():
                raise AssertionError("Derived output differs: " + str(relative))
        print(f"DERIVED_FILES_MATCH={len(outputs)}")
    print("REPRODUCTION_STATUS=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
