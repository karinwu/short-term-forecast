"""
Upload the built Space folders to Hugging Face, creating the Spaces on the
first run. Needs a write token in ``HF_TOKEN``.

    python app/deploy_spaces.py --dist dist --owner karinwu
"""

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

# Built folder -> (Space name, Space SDK).
SPACES = {
    "static": ("short-term-forecast", "static"),
    "streamlit": ("short-term-forecast-app", "docker"),
}


def deploy(dist: Path, owner: str, message: str) -> None:
    api = HfApi(token=os.environ["HF_TOKEN"])
    for folder, (name, sdk) in SPACES.items():
        repo_id = f"{owner}/{name}"
        api.create_repo(
            repo_id, repo_type="space", space_sdk=sdk, exist_ok=True
        )
        api.upload_folder(
            repo_id=repo_id,
            repo_type="space",
            folder_path=dist / folder,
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
