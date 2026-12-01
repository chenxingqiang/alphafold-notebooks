"""The Protenix submodule is pinned to the reviewed commit."""

import subprocess
from pathlib import Path

import pytest

PIN = "85767b811c40ed46e73a9b39519cf6bfca8701ba"
ROOT = Path(__file__).resolve().parents[2]
CHECKOUT = ROOT / "protenix/ref-src/protenix-official"


def test_checkout_is_pinned():
    if not (CHECKOUT / ".git").exists():
        pytest.skip("submodule checkout is absent; the gitlink assertion covers the pin")
    sha = subprocess.check_output(
        ["git", "-C", str(CHECKOUT), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    assert sha == PIN


def test_gitmodules_records_the_submodule():
    text = (ROOT / ".gitmodules").read_text(encoding="utf-8")
    assert "path = protenix/ref-src/protenix-official" in text
    assert "url = https://github.com/bytedance/Protenix.git" in text


def test_gitlink_records_the_pin():
    line = subprocess.check_output(
        ["git", "ls-files", "-s", "protenix/ref-src/protenix-official"],
        cwd=ROOT,
        text=True,
    ).strip()
    assert line.startswith(f"160000 {PIN}")
