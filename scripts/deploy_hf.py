"""Deploy to Hugging Face Spaces by pointing each Space at the image CI pushed to GHCR.

    HF_TOKEN=... HF_USERNAME=... GHCR_OWNER=<github-owner> GITHUB_SHA=<commit> python scripts/deploy_hf.py

Each Space (Docker SDK, free CPU tier) contains only a README and a one-line Dockerfile:
    FROM ghcr.io/<owner>/smogcast-api:sha-<7>
so the cloud runs exactly the image that passed CI (built once, tested, deployed). Rolling back =
re-running this with an older commit SHA. The GHCR packages must be public for HF to pull them.

  <user>/smogcast-api  FastAPI + PatchTST, port 8000
  <user>/smogcast-ui   Streamlit, API_URL -> https://<user>-smogcast-api.hf.space
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

REPO_URL = "https://github.com/RizwanArshad845/MLOPS-PROJECT"


def space_readme(title: str, port: int, desc: str, image: str) -> str:
    return (f"---\ntitle: {title}\nemoji: 🌫️\ncolorFrom: gray\ncolorTo: red\nsdk: docker\napp_port: {port}\n"
            f"pinned: false\nshort_description: {desc}\n---\n\n# {title}\n\n{desc}\n\n"
            f"Runs the CI-built image `{image}`.\n\nSource, CI/CD and docs: {REPO_URL}\n")


def push_space(api: HfApi, repo: str, image: str, readme: str, tag: str, variables: dict | None = None) -> None:
    api.create_repo(repo, repo_type="space", space_sdk="docker", exist_ok=True)
    for k, v in (variables or {}).items():
        api.add_space_variable(repo, k, v)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "Dockerfile").write_text(f"FROM {image}\n", encoding="utf-8", newline="\n")
        (d / "README.md").write_text(readme, encoding="utf-8", newline="\n")
        # delete_patterns removes source files from older (build-from-source) deploys
        api.upload_folder(repo_id=repo, repo_type="space", folder_path=d, commit_message=f"deploy {tag}",
                          delete_patterns=["*", "**/*"])


def main() -> None:
    token, user = os.environ["HF_TOKEN"], os.environ["HF_USERNAME"]
    owner = os.environ.get("GHCR_OWNER", "RizwanArshad845").lower()
    tag = os.getenv("IMAGE_TAG") or f"sha-{os.environ.get('GITHUB_SHA', '')[:7]}"
    if tag == "sha-":
        raise SystemExit("set GITHUB_SHA or IMAGE_TAG")
    api = HfApi(token=token)
    host = user.lower().replace("_", "-")
    api_url = f"https://{host}-smogcast-api.hf.space"

    api_image = f"ghcr.io/{owner}/smogcast-api:{tag}"
    push_space(api, f"{user}/smogcast-api", api_image,
               space_readme("SmogCast API", 8000, "PatchTST 48h AQI forecast API for Lahore (FastAPI)", api_image),
               tag)
    ui_image = f"ghcr.io/{owner}/smogcast-ui:{tag}"
    push_space(api, f"{user}/smogcast-ui", ui_image,
               space_readme("SmogCast UI", 8501, "Live 48h AQI forecast dashboard for Lahore (Streamlit)", ui_image),
               tag, {"API_URL": api_url})

    print(f"API: {api_url}/docs   ({api_image})")
    print(f"UI : https://{host}-smogcast-ui.hf.space   ({ui_image})")
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"api_url={api_url}\n")


if __name__ == "__main__":
    main()
