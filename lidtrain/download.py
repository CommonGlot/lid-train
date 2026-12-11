"""Download the GlotLID corpus (the data/ folder) from Hugging Face at a pinned revision.

The corpus (cis-lmu/glotlid-corpus) is gated: accept its terms on Hugging Face and log in (`hf auth login`) or set
HF_TOKEN. The token is read from there only; nothing here writes it anywhere.
"""
import json
import os
from pathlib import Path

REPO = "cis-lmu/glotlid-corpus"


def resolve(revision: str = "main", repo: str = REPO, token=None) -> str:
    """The commit id a branch, tag or commit prefix points to."""
    from huggingface_hub import HfApi

    return HfApi(token=token).dataset_info(repo, revision=revision).sha


def download(work: Path, revision: str = "main", repo: str = REPO, token=None, workers: int = 8, log=print) -> Path:
    """Download data/ of the corpus at `revision` into WORK/corpus/<commit>/ (skipped when already complete).
    Returns that folder; it holds corpus.json with the repo, the requested revision and the commit."""
    from huggingface_hub import snapshot_download

    token = token or os.environ.get("HF_TOKEN") or None  # an empty variable means "not set"
    sha = resolve(revision, repo, token)
    out = Path(work) / "corpus" / sha
    meta = out / "corpus.json"
    if meta.exists():
        log(f"corpus {sha[:7]} already downloaded: {out}")
        return out
    log(f"downloading {repo} data/ at {revision} = {sha[:7]} to {out}")
    snapshot_download(repo, repo_type="dataset", revision=sha, allow_patterns=["data/**"], local_dir=str(out),
                      token=token, max_workers=workers)
    labels = sorted(p.name for p in (out / "data").iterdir() if p.is_dir())
    files = sum(1 for _ in (out / "data").glob("*/*.txt"))
    meta.write_text(json.dumps({"repo": repo, "revision": revision, "commit": sha, "labels": len(labels),
                                "files": files}, indent=1) + "\n")
    log(f"corpus {sha[:7]}: {len(labels)} labels, {files} files")
    return out
