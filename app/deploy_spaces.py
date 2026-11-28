"""
Upload the built results page to its static Hugging Face Space, creating the
Space on the first run. Needs a write token in ``HF_TOKEN``.

    python app/deploy_spaces.py --dist dist --owner karinwu

Only a static Space: Hugging Face hosts those for free, while Docker and
Gradio Spaces need a PRO subscription.
"""

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

SPACE = "short-term-forecast"


def deploy(dist: Path, owner: str, message: str) -> None:
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo_id = f"{owner}/{SPACE}"
    api.create_repo(
        repo_id, repo_type="space", space_sdk="static", exist_ok=True
    )
    api.upload_folder(
        repo_id=repo_id,
        repo_type="space",
        folder_path=dist,
        commit_message=message,
        # Remove files the new build no longer has (.gitattributes stays).
        delete_patterns=["*"],
    )
    print(f"deployed https://huggingface.co/spaces/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--owner", default="karinwu")
    parser.add_argument("--message", default="Deploy from GitHub Actions")
    args = parser.parse_args()
    deploy(args.dist, args.owner, args.message)


if __name__ == "__main__":
    main()
