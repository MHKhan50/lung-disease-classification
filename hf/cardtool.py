"""Small helpers shared by the Hugging Face update scripts (copied into each repo so each stays standalone)."""
from __future__ import annotations
import re
import sys
import tempfile
from pathlib import Path


def set_section(card: str, marker: str, section: str, before: str | None = None) -> str:
    """Insert or replace a block marked <!-- marker --> ... <!-- /marker -->.

    A new block goes just before the heading line `before` (e.g. "## Training"), or at the end if that heading is absent.
    """
    block = f"<!-- {marker} -->\n{section.strip()}\n<!-- /{marker} -->\n"
    pat = re.compile(rf"<!-- {re.escape(marker)} -->.*?<!-- /{re.escape(marker)} -->\n?", re.S)
    if pat.search(card):
        return pat.sub(lambda _m: block, card)
    if before:
        m = re.search(rf"^{re.escape(before)}\s*$", card, re.M)
        if m:
            return card[:m.start()] + block + "\n" + card[m.start():]
    return card.rstrip() + "\n\n" + block


def update_card(repo_id: str, repo_type: str, edits, uploads, message: str, apply: bool, transform=None):
    """edits: list of (marker, section, before). uploads: list of (local_path, path_in_repo)."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    old = Path(hf_hub_download(repo_id, "README.md", repo_type=repo_type, force_download=True)).read_text(encoding="utf-8")
    new = old
    for marker, section, before in edits:
        new = set_section(new, marker, section, before)
    if transform:
        new = transform(new)
    for local, _ in uploads:
        if not Path(local).is_file():
            sys.exit(f"missing file: {local}")
    print(f"{repo_id}: card {len(old):,} -> {len(new):,} characters; files: {[p for _, p in uploads] or 'none'}")
    if not apply:
        print("dry run (add --apply to upload)")
        return
    for local, path in uploads:
        api.upload_file(path_or_fileobj=str(local), path_in_repo=path, repo_id=repo_id, repo_type=repo_type,
                        commit_message=f"{message}: {path}")
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
        f.write(new)
    api.upload_file(path_or_fileobj=f.name, path_in_repo="README.md", repo_id=repo_id, repo_type=repo_type,
                    commit_message=message)
    print(f"done: https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{repo_id}")


def add_config(card: str, name: str, data_files: str) -> tuple[str, bool]:
    """Add a dataset config to the YAML header if the card already lists configs. Returns (card, added)."""
    if not card.startswith("---\n"):
        return card, False
    end = card.index("\n---", 4)
    head, rest = card[4:end].split("\n"), card[end:]
    if f"config_name: {name}" in card:
        return card, True
    if "configs:" not in head:
        return card, False
    i = head.index("configs:") + 1
    while i < len(head) and (head[i].startswith("-") or head[i].startswith(" ")):
        i += 1
    head[i:i] = [f"- config_name: {name}", f"  data_files: {data_files}"]
    return "---\n" + "\n".join(head) + rest, True
