"""Entry point used by setuptools to launch Streamlit without another shell shim."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Delegates to Streamlit CLI so ``gemma-ui`` opens the browser UI reliably."""

    application_file_path = Path(__file__).resolve().parent / "streamlit_app.py"
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(application_file_path),
            "--browser.gatherUsageStats",
            "false",
        ]
    )
