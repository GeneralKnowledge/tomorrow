"""Download the pinned sources listed in data/sentiment/sources.json and verify them.

Every URL names a git commit, so its content cannot change underneath us. Each file is checked
against the SHA-256 recorded when the manifest was written; a mismatch is an error, never a
silent update. Each retrieval is appended to fetch_log.jsonl (committed, append-only) with its time.

    python -m tomorrow.sentiment.fetch [--data-dir data/sentiment]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "sentiment"


class ChecksumMismatch(RuntimeError):
    pass


def load_manifest(data_dir: Path) -> list[dict]:
    return json.loads((data_dir / "sources.json").read_text(encoding="utf-8"))["sources"]


def raw_path(data_dir: Path, source_id: str) -> Path:
    return data_dir / "raw" / f"{source_id}.csv"


def verify(path: Path, sha256: str) -> bool:
    return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256


def fetch_all(data_dir: Path = DEFAULT_DATA_DIR, opener=urllib.request.urlopen) -> list[dict]:
    (data_dir / "raw").mkdir(parents=True, exist_ok=True)
    log = []
    for src in load_manifest(data_dir):
        path = raw_path(data_dir, src["id"])
        if verify(path, src["sha256"]):
            continue
        with opener(src["url"], timeout=60) as resp:
            body = resp.read()
        digest = hashlib.sha256(body).hexdigest()
        if digest != src["sha256"]:
            raise ChecksumMismatch(f"{src['id']}: expected {src['sha256']}, got {digest}")
        path.write_bytes(body)
        entry = {"id": src["id"], "url": src["url"], "sha256": digest,
                 "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with (data_dir / "fetch_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        log.append(entry)
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = ap.parse_args()
    got = fetch_all(args.data_dir)
    print(f"fetched {len(got)} file(s); all {len(load_manifest(args.data_dir))} sources verified")


if __name__ == "__main__":
    main()
