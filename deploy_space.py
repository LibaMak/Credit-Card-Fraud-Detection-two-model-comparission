"""Deploy hf_space/ to a PUBLIC Gradio Space on Hugging Face.

Uses the logged-in Hugging Face CLI session only (no hard-coded tokens).
If Hugging Face refuses free Gradio Space creation or building (e.g. quota limit
or paid plan requirement), prints the exact error text and exits cleanly without
attempting workarounds or asking for credentials.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent
HF_SPACE_DIR = PROJECT_ROOT / "hf_space"
SPACE_ID = "LibaMaknojia/ccfd-comparison"
SPACE_PAGE_URL = f"https://huggingface.co/spaces/{SPACE_ID}"
LIVE_URL = "https://libamaknojia-ccfd-comparison.hf.space"

POLL_INTERVAL_S = 10
MAX_WAIT_S = 600


def main() -> int:
    t0 = time.perf_counter()
    api = HfApi()

    try:
        who = api.whoami()
        print(f"[deploy_space] Authenticated via HF CLI as: {who.get('name')}", flush=True)

        print(f"[deploy_space] Creating/checking PUBLIC Gradio Space: {SPACE_ID} ...", flush=True)
        api.create_repo(
            repo_id=SPACE_ID,
            repo_type="space",
            space_sdk="gradio",
            private=False,
            exist_ok=True,
        )

        print(f"[deploy_space] Uploading {HF_SPACE_DIR} -> {SPACE_ID} ...", flush=True)
        api.upload_folder(
            folder_path=str(HF_SPACE_DIR),
            repo_id=SPACE_ID,
            repo_type="space",
            ignore_patterns=[".gitkeep", "__pycache__/*", "*.pyc"],
            commit_message="Deploy CCFD Paper A vs Paper B Gradio Space",
        )
    except Exception as exc:
        print("\n[deploy_space] ERROR from Hugging Face (stopping cleanly):", flush=True)
        print(repr(exc), flush=True)
        print(str(exc), flush=True)
        return 1

    print(f"\n[deploy_space] Space page URL: {SPACE_PAGE_URL}", flush=True)
    print(f"[deploy_space] Live URL      : {LIVE_URL}", flush=True)
    print(f"[deploy_space] Waiting up to {MAX_WAIT_S}s for Space build ...", flush=True)

    last_stage = None
    while time.perf_counter() - t0 < MAX_WAIT_S:
        try:
            runtime = api.get_space_runtime(SPACE_ID)
            stage = runtime.stage
        except Exception as exc:
            print("\n[deploy_space] ERROR checking Space runtime (stopping cleanly):", flush=True)
            print(str(exc), flush=True)
            return 1

        if stage != last_stage:
            print(
                f"  [{time.perf_counter() - t0:6.1f}s] Space stage: {stage}",
                flush=True,
            )
            last_stage = stage

        if stage == "RUNNING":
            print(f"[deploy_space] Space is RUNNING! Running test_api.py against {LIVE_URL} ...", flush=True)
            res = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "test_api.py"), LIVE_URL],
                check=False,
            )
            print(
                f"[deploy_space] Done in {time.perf_counter() - t0:.1f}s (test_api exit={res.returncode}).",
                flush=True,
            )
            return res.returncode

        if stage in {
            "BUILD_ERROR",
            "RUNTIME_ERROR",
            "CONFIG_ERROR",
            "PAUSED",
            "STOPPED",
            "NO_APP_FILE",
        }:
            print(
                f"\n[deploy_space] Space entered non-running stage: {stage}",
                flush=True,
            )
            raw = getattr(runtime, "raw", None)
            if raw:
                print(f"[deploy_space] Runtime details: {raw}", flush=True)
            return 1

        time.sleep(POLL_INTERVAL_S)

    print(
        f"\n[deploy_space] Timed out waiting for {SPACE_ID} after {MAX_WAIT_S}s "
        f"(last stage: {last_stage}).",
        flush=True,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
