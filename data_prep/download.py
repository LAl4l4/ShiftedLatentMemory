"""从 MedRAG/pubmed 下载固定的几个 PubMed 分片（标题 + 摘要）：固定 commit、断点续传、SHA-256 校验。

文件清单和校验和在 data_prep/source.json（随仓库）；没有这个文件时用 --refresh 从 HF API 重建。
下载代码照搬 BlockParallelLM/data_prep/download.py。

  python -m data_prep.download --output data/raw
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request

REPO = "MedRAG/pubmed"
REVISION = "33da3593d5756bc04c8909f170003c0b14197957"
BASE = "https://huggingface.co"
SOURCE = Path(__file__).resolve().parent / "source.json"
# 训练：均匀间隔的 9 个分片；评测：另一个独立分片（PMID 不重叠，没有摘要同时出现在两边）。
TRAIN_SHARDS = [f"pubmed23n{n:04d}.jsonl" for n in range(550, 1000, 50)]
EVAL_SHARDS = ["pubmed23n0975.jsonl"]


def request(url: str, **headers):
    return urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "research-data-prep/0.1", **headers}), timeout=60)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, path: Path, size: int, checksum: str):
    """已完成的文件先校验；未完成的从 .partial 的末尾继续下载。"""
    if path.exists() and path.stat().st_size == size and sha256(path) == checksum:
        print(f"Verified existing {path.name}", flush=True)
        return
    partial = path.with_suffix(path.suffix + ".partial")
    for attempt in range(5):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > size:
                partial.write_bytes(b"")
                offset = 0
            if offset < size:
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with request(url + f"?download=true&ts={time.time_ns()}", **headers) as response:
                    if offset and response.status != 206:
                        offset = 0
                    print(f"Downloading {path.name}: {offset / 1e6:.1f}/{size / 1e6:.1f} MB", flush=True)
                    with partial.open("ab" if offset else "wb") as output:
                        shutil.copyfileobj(response, output, 4 << 20)
            if partial.stat().st_size != size:
                raise RuntimeError(f"Incomplete download: {partial.stat().st_size} != {size}")
            if sha256(partial) != checksum:
                partial.unlink()
                raise RuntimeError("SHA-256 mismatch; discarded corrupt partial file")
            partial.replace(path)
            print(f"Verified {path.name}", flush=True)
            return
        except Exception as error:
            if attempt == 4:
                raise
            print(f"Retry {attempt + 1}/4: {error}", flush=True)
            time.sleep(min(2 ** attempt, 8))


def build_source():
    with request(f"{BASE}/api/datasets/{REPO}/tree/{REVISION}/chunk") as stream:
        entries = {Path(e["path"]).name: e for e in json.load(stream)}
    files = []
    for split, names in (("train", TRAIN_SHARDS), ("eval", EVAL_SHARDS)):
        for name in names:
            e = entries[name]
            files.append({"split": split, "path": e["path"], "size": e["size"], "sha256": e["lfs"]["oid"]})
    return {"repo": REPO, "revision": REVISION, "url": f"{BASE}/datasets/{REPO}",
            "note": "PubMed 2023 baseline snippets (title + abstract) as packaged by MedRAG", "files": files}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, default=Path("data/raw"))
    p.add_argument("--refresh", action="store_true", help="从 HF API 重建 data_prep/source.json")
    args = p.parse_args()
    if args.refresh or not SOURCE.exists():
        SOURCE.write_text(json.dumps(build_source(), indent=2) + "\n", encoding="utf-8")
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copy(SOURCE, args.output / "source.json")
    print(f"{source['repo']}@{source['revision'][:7]}: {len(source['files'])} files, "
          f"{sum(f['size'] for f in source['files']) / 1e9:.2f} GB", flush=True)
    for entry in source["files"]:
        download(f"{BASE}/datasets/{source['repo']}/resolve/{source['revision']}/{entry['path']}",
                 args.output / Path(entry["path"]).name, entry["size"], entry["sha256"])
    print("All shards downloaded and verified.", flush=True)


if __name__ == "__main__":
    main()
