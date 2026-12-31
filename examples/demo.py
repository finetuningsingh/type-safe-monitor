"""Run the file watcher with two scripted decisions, entirely offline."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from type_safe_monitor_cli import cli


def demo() -> int:
    with TemporaryDirectory() as folder:
        log = Path(folder) / "progress.log"
        log.write_text("Step 1 of 2 complete.\n", encoding="utf-8")

        def decide(*, state, **kwargs):
            text = state["evidence_change"][0]["text"]
            if "Step 1" in text:
                print("Step 1 finished. The scripted decision is 0.12, so wait.", file=sys.stderr)
                with log.open("a", encoding="utf-8") as output:
                    output.write("Step 2 of 2 complete. Results ready.\n")
                return 0.12, {}, 0
            print("Results ready. The scripted decision is 0.91, so wake.", file=sys.stderr)
            return 0.91, {}, 0

        with patch.object(cli, "ask_jev", decide), patch.dict(
            os.environ, {"OPENROUTER_API_KEY": "offline-placeholder", "JEV_ENDPOINT": cli.DEFAULT_ENDPOINT}
        ):
            return cli.main([
                "wait", "--log", str(log), "--task", "Check results once both steps finish.",
                "--settle-seconds", "0.05", "--poll-seconds", "0.05", "--quiet",
            ])


if __name__ == "__main__":
    raise SystemExit(demo())
