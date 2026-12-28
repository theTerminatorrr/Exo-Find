"""Hashes and environment details recorded with every run."""
import hashlib
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# SHA-256 of the raw files behind the archived results (docs/phase3/legacy/experiment_log.jsonl)
KNOWN_RAW = {
    "exoTrain.csv": "6f04167636d2fcdce44af6fd5cbef359d8af033ce8457d8c8e917fdb822e044c",
    "exoTest.csv": "0b9f9aabcaf4058fd38d99431e61e29eeb031d5073c3b74f6139a917356bd163",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def environment():
    info = {"python": platform.python_version(), "os": platform.platform()}
    for name in ("numpy", "scipy", "pandas", "scikit-learn", "keras", "tensorflow-cpu", "tensorflow"):
        try:
            info[name] = version(name)
        except PackageNotFoundError:
            pass
    for key, cmd in (("git_commit", ["git", "rev-parse", "HEAD"]),
                     ("gpu", ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader"])):
        try:
            info[key] = subprocess.check_output(cmd, cwd=ROOT, text=True,
                                                stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            info[key] = None
    return info
