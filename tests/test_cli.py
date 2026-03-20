from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from marker4.encoding import encode_value
from marker4.render import render_png


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    return subprocess.run(
        [sys.executable, "-m", "marker4", *args],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_cli_encode_and_decode(tmp_path: Path) -> None:
    png_path = tmp_path / "marker.png"
    encoded = run_cli("encode", "10", "--png", str(png_path))
    assert encoded.returncode == 0, encoded.stderr
    assert png_path.exists()

    decoded = run_cli("decode", str(png_path))
    assert decoded.returncode == 0, decoded.stderr
    assert "value=10" in decoded.stdout


def test_cli_to_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "markers.pdf"
    result = run_cli("to_pdf", str(pdf_path), "1/4:1", "1/4:2", "1/2:3")
    assert result.returncode == 0, result.stderr
    assert pdf_path.exists()


def test_cli_benchmark_json() -> None:
    result = run_cli("benchmark", "--trials-per-value", "1", "--seed", "0", "--json")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["total_trials"] == 16


def test_cli_decode_invalid_image(tmp_path: Path) -> None:
    image_path = tmp_path / "invalid.png"
    render_png(encode_value(12), image_path)
    image_path.write_bytes(b"not a png")
    result = run_cli("decode", str(image_path))
    assert result.returncode != 0
