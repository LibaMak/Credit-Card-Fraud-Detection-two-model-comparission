"""Scan repository text files for accidental secret/token leaks."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

SKIP_DIRS = {
    ".git",
    "data",
    "models",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
}

SKIP_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".npz",
    ".joblib",
    ".pt",
    ".pth",
    ".csv",
    ".pyc",
    ".ico",
    ".woff",
    ".woff2",
}

# Build patterns dynamically so this scanner does not flag itself.
PATTERNS = [
    ("hf" + "_", False),
    ("token" + "=", True),
]


def scan_repo(root: Path) -> list[tuple[Path, int, str, str]]:
    findings: list[tuple[Path, int, str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() in SKIP_EXTS:
                continue
            try:
                content = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for line_no, line in enumerate(content.splitlines(), start=1):
                line_lower = line.lower()
                for pattern, case_insensitive in PATTERNS:
                    haystack = line_lower if case_insensitive else line
                    needle = pattern.lower() if case_insensitive else pattern
                    if needle in haystack:
                        rel = fpath.relative_to(root)
                        findings.append((rel, line_no, pattern, line.strip()[:120]))
    return findings


def main() -> int:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent
    print(f"[check_leaks] Scanning {root} ...", flush=True)
    findings = scan_repo(root)
    for rel, line_no, pattern, snippet in findings:
        print(f"LEAK CANDIDATE: {rel}:{line_no} [{pattern}] -> {snippet}")
    elapsed = time.perf_counter() - t0
    print(
        f"[check_leaks] Done in {elapsed:.2f}s. Total findings: {len(findings)}",
        flush=True,
    )
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
