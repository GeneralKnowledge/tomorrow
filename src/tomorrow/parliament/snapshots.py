"""Content-addressed store of raw source payloads.

Every response Tomorrow ingests is kept byte-for-byte, named by its SHA-256,
with the time it was retrieved. Evidence points at snapshots, so the exact
information behind a forecast can always be replayed. Files are never
overwritten.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class Snapshot:
    sha256: str
    url: str
    retrieved_at: datetime
    path: Path

    def json(self):
        return json.loads(self.path.read_bytes())


class SnapshotStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        (self.root / "blobs").mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.jsonl"

    def put(self, url: str, body: bytes, retrieved_at: datetime) -> Snapshot:
        digest = hashlib.sha256(body).hexdigest()
        path = self.root / "blobs" / f"{digest}.json"
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(body)
            tmp.rename(path)
        with self.index_path.open("a", encoding="utf-8") as index:
            index.write(json.dumps({"sha256": digest, "url": url, "retrieved_at": retrieved_at.isoformat()}) + "\n")
        return Snapshot(digest, url, retrieved_at, path)

    def entries(self) -> list[Snapshot]:
        if not self.index_path.exists():
            return []
        out = []
        for line in self.index_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                out.append(
                    Snapshot(item["sha256"], item["url"], datetime.fromisoformat(item["retrieved_at"]),
                             self.root / "blobs" / f"{item['sha256']}.json")
                )
        return out
