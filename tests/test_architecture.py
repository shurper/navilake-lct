from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_import_linter_contracts() -> None:
    config_path = Path(__file__).resolve().parent.parent / "importlinter.ini"
    result = subprocess.run(
        [sys.executable, "-m", "importlinter.cli", "--config", str(config_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        output = "\n".join(filter(None, [result.stdout.strip(), result.stderr.strip()]))
        raise AssertionError(f"import-linter found contract violations:\n{output}")
