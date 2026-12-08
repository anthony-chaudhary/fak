"""Host-runnable dry run for the end-to-end coherence family in cuda_acceptance.sh (#13936).

No GPU is needed. The test drives the shell comparator and the no-fallback engine check
through `bash tools/cuda_acceptance.sh --selftest-e2e`, which must FAIL on a deliberately
broken token stream and on a CPU-fallback receipt, and PASS on a clean CUDA receipt.
"""

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "cuda_acceptance.sh"


def _bash() -> str:
    git_bash = Path("C:/Program Files/Git/bin/bash.exe")
    if git_bash.exists():
        return str(git_bash)
    found = shutil.which("bash")
    assert found, "bash is required to run tools/cuda_acceptance.sh"
    return found


def test_e2e_family_is_registered_in_the_manifest():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "run_e2e_coherence_family" in text
    assert "e2e coherence + no-fallback (#13936" in text


def test_comparator_and_no_fallback_check_reject_broken_output():
    proc = subprocess.run(
        [_bash(), str(SCRIPT), "--selftest-e2e"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=120,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    assert "selftest-e2e: PASS" in out, out
    assert "garbage output FAILs" in out, out
    assert "CPU-fallback engine FAILs" in out, out
