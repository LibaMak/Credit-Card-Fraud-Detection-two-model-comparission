"""Deploy frontend/ to a PUBLIC Static Space on Hugging Face.

Uses the logged-in Hugging Face CLI session only (no hard-coded tokens).
Static Spaces are free for all Hugging Face accounts.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
SPACE_ID = "LibaMaknojia/ccfd-3d-frontend"
SPACE_PAGE_URL = f"https://huggingface.co/spaces/{SPACE_ID}"
LIVE_URL = "https://libamaknojia-ccfd-3d-frontend.hf.space"


def main() -> int:
    t0 = time.perf_counter()
    api = HfApi()

    try:
        who = api.whoami()
        print(f"[deploy_frontend] Authenticated via HF CLI as: {who.get('name')}", flush=True)

        print(f"[deploy_frontend] Creating/checking PUBLIC Static Space: {SPACE_ID} ...", flush=True)
        api.create_repo(
            repo_id=SPACE_ID,
            repo_type="space",
            space_sdk="static",
            private=False,
            exist_ok=True,
        )

        print(f"[deploy_frontend] Uploading {FRONTEND_DIR} -> {SPACE_ID} ...", flush=True)
        api.upload_folder(
            folder_path=str(FRONTEND_DIR),
            repo_id=SPACE_ID,
            repo_type="space",
            ignore_patterns=[".gitkeep", "*.tmp", ".DS_Store", "assets/**"],
            delete_patterns=["assets/**", "assets_loader.js", "looktest.html"],
            commit_message="Deploy rebuilt Banque Europeenne 3D UI wired to improved XGBoost/MLP/Chief C models",
        )
    except Exception as exc:
        print("\n[deploy_frontend] ERROR from Hugging Face:", flush=True)
        print(str(exc), flush=True)
        return 1

    print(f"\n[deploy_frontend] Space page URL: {SPACE_PAGE_URL}", flush=True)
    print(f"[deploy_frontend] Live URL      : {LIVE_URL}", flush=True)
    print(f"[deploy_frontend] Done in {time.perf_counter() - t0:.2f}s.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
