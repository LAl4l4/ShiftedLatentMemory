"""多领域语料：monology/pile-uncopyrighted（The Pile 去掉有版权子集后的版本，17 个领域，meta.pile_set_name）。

为什么换掉 PubMed：PubMed 的留出摘要和训练集几乎不共享具体事实，记忆能迁移的只剩"整个领域的统计"，
一个常数向量（const_bias）就拿走了 Oracle 收益的 57%。混合 17 个领域后，单个常数向量没法同时适配。

数据（固定 commit）：
- 训练：train/00.jsonl.zst 的前 --train-bytes 字节（HF 上的分片本身已混洗，前缀就是随机文档样本）；
  截断处的残行丢掉。下载的字节数和 SHA-256 记进 metadata。
- 评测：完整的 val.jsonl.zst（独立于训练分片）。
- 领域比例 = 原始比例（不做温度采样）。长文档（书、论文、IRC 日志）切成约 CHUNK_CHARS 字符的片段，
  以片段为单位从池子里均匀随机抽，抽满 token 预算为止：各领域 token 比例的期望等于池子的原始比例，
  又不会让单本书占掉评测的一大块。片段在空白处切开；同一文档的片段之间不加分隔，不同片段之间加 <|endoftext|>。
- 去重：评测里所有文档（全文归一化空白后 SHA-256）出现在训练池里的整篇丢掉；片段级再做一次精确去重。
- 输出格式和 data_prep/prepare.py 相同（train.bin / eval.bin / *.offsets.npy / *.jsonl / metadata.json），
  *.jsonl 每行多一个 domain 字段，报告按领域拆分用。

  python -m data_prep.pile download --output data/raw-pile
  python -m data_prep.pile prepare --raw data/raw-pile --output data/prepared-pile
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np

REPO = "monology/pile-uncopyrighted"
REVISION = "3be90335b66f24456a5d6659d9c8d208c0357119"
BASE = "https://huggingface.co"
TRAIN_FILE = "train/00.jsonl.zst"
EVAL_FILE = "val.jsonl.zst"
CHUNK_CHARS = 16_000          # ≈ 4k Qwen token
MIN_CHUNK_CHARS = 200


def request(url, **headers):
    import urllib.request
    return urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "research-data-prep/0.1", **headers}), timeout=60)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, path: Path, size: int):
    """下载前 size 字节（断点续传）。"""
    if path.exists() and path.stat().st_size == size:
        print(f"Have {path.name} ({size / 1e6:.0f} MB)", flush=True)
        return
    partial = path.with_suffix(path.suffix + ".partial")
    for attempt in range(8):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset < size:
                with request(url, Range=f"bytes={offset}-{size - 1}") as response:
                    if offset and response.status != 206:
                        offset = 0
                    print(f"Downloading {path.name}: {offset / 1e6:.0f}/{size / 1e6:.0f} MB", flush=True)
                    with partial.open("ab" if offset else "wb") as out:
                        shutil.copyfileobj(response, out, 4 << 20)
            if partial.stat().st_size != size:
                raise RuntimeError(f"Incomplete: {partial.stat().st_size} != {size}")
            partial.replace(path)
            return
        except Exception as error:
            if attempt == 7:
                raise
            print(f"Retry {attempt + 1}: {error}", flush=True)
            time.sleep(min(2 ** attempt, 16))


def download(args):
    with request(f"{BASE}/api/datasets/{REPO}/tree/{REVISION}?recursive=true") as stream:
        sizes = {e["path"]: e["size"] for e in json.load(stream) if e["type"] == "file"}
    args.output.mkdir(parents=True, exist_ok=True)
    plan = [("train", TRAIN_FILE, min(args.train_bytes, sizes[TRAIN_FILE])), ("eval", EVAL_FILE, sizes[EVAL_FILE])]
    files = []
    for split, rel, size in plan:
        path = args.output / rel.replace("/", "_")
        fetch(f"{BASE}/datasets/{REPO}/resolve/{REVISION}/{rel}", path, size)
        files.append({"split": split, "path": rel, "local": path.name, "bytes": size, "full_size": sizes[rel],
                      "sha256_downloaded": sha256(path)})
        print(f"Verified {path.name}: {size / 1e6:.0f} MB", flush=True)
    source = {"repo": REPO, "revision": REVISION, "url": f"{BASE}/datasets/{REPO}", "files": files,
              "note": "train = byte prefix of train/00 (truncated trailing record dropped); eval = full val"}
    (args.output / "source.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")


def read_docs(path: Path):
    """逐条读 .jsonl.zst；前缀截断导致的最后一条残行（或解压到流末尾报错）直接结束。"""
    import zstandard
    with path.open("rb") as f:
        reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8", errors="strict")
        try:
            for line in reader:
                if not line.endswith("\n"):
                    return
                row = json.loads(line)
                yield row["meta"]["pile_set_name"], row["text"]
        except (zstandard.ZstdError, UnicodeDecodeError, json.JSONDecodeError):
            return


def norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def chunks(text: str):
    """切成约 CHUNK_CHARS 字符的片段，切点往后找最近的空白；太短的尾巴并进前一段。"""
    out, start, n = [], 0, len(text)
    while start < n:
        end = min(n, start + CHUNK_CHARS)
        if end < n:
            ws = next((i for i in range(end, min(n, end + 2000)) if text[i].isspace()), end)
            end = ws
        out.append(text[start:end])
        start = end
    if len(out) > 1 and len(out[-1]) < MIN_CHUNK_CHARS:
        tail = out.pop()
        out[-1] += tail
    return [c for c in out if len(c.strip()) >= MIN_CHUNK_CHARS]


def pool_stats(path, skip):
    """第一遍：片段总数（抽样率用）和各领域字符数（原始比例）。"""
    n_chunks, chars, docs = 0, collections.Counter(), collections.Counter()
    for domain, text in read_docs(path):
        if skip is not None and norm_hash(text) in skip:
            continue
        cs = chunks(text)
        n_chunks += len(cs)
        chars[domain] += sum(map(len, cs))
        docs[domain] += 1
    return n_chunks, chars, docs


def sample(path, budget, rate, seed, tokenizer, eos_id, skip, seen):
    """第二遍：每个片段以概率 rate 入选（固定 seed），分词、全局打乱、取满 budget 个 token。"""
    rng = random.Random(seed)
    picked = []
    for doc_idx, (domain, text) in enumerate(read_docs(path)):
        if skip is not None and norm_hash(text) in skip:
            continue
        for chunk_idx, c in enumerate(chunks(text)):
            if rng.random() < rate:
                picked.append((domain, doc_idx, chunk_idx, c))
    random.Random(seed + 1000).shuffle(picked)
    records, arrays, total = [], [], 0
    for start in range(0, len(picked), 4096):
        group = []
        for domain, doc_idx, chunk_idx, c in picked[start:start + 4096]:
            digest = norm_hash(c)
            if digest not in seen:
                seen.add(digest)
                group.append((domain, doc_idx, chunk_idx, c, digest))
        encs = tokenizer.encode_batch([g[3] for g in group], add_special_tokens=False)
        for (domain, doc_idx, chunk_idx, _, digest), enc in zip(group, encs):
            arrays.append(np.asarray(enc.ids + [eos_id], dtype="<u4"))
            records.append({"domain": domain, "doc": doc_idx, "chunk": chunk_idx, "sha256": digest})
            total += len(arrays[-1])
            if total >= budget:
                return records, arrays
    raise RuntimeError(f"Pool too small: {total:,} < {budget:,} tokens; raise rate/--train-bytes")


def prepare(args):
    from tokenizers import Tokenizer
    from huggingface_hub import hf_hub_download

    from data_prep.prepare import write_split
    from slm.model import QWEN, QWEN_REVISION

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a new/empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    source = json.loads((args.raw / "source.json").read_text(encoding="utf-8"))
    paths = {f["split"]: args.raw / f["local"] for f in source["files"]}
    for f in source["files"]:
        if paths[f["split"]].stat().st_size != f["bytes"]:
            raise RuntimeError(f"{f['local']} size mismatch; rerun download")
    tok_path = Path(hf_hub_download(QWEN, "tokenizer.json", revision=QWEN_REVISION))
    tokenizer = Tokenizer.from_file(str(tok_path))
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    assert eos_id == 151643, eos_id

    print("Hashing eval documents...", flush=True)
    eval_hashes = {norm_hash(t) for _, t in read_docs(paths["eval"])}
    stats = {}
    for split, skip in (("eval", None), ("train", eval_hashes)):
        n, chars, docs = pool_stats(paths[split], skip)
        stats[split] = {"chunks": n, "chars": dict(chars), "docs": dict(docs)}
        print(f"{split} pool: {sum(docs.values()):,} docs, {n:,} chunks, {sum(chars.values()) / 1e9:.2f}G chars", flush=True)
    seen = set()
    out = {}
    for split, budget, seed, skip in (("eval", args.eval_tokens, args.seed + 1, None),
                                      ("train", args.train_tokens, args.seed, eval_hashes)):
        # 抽样率按字符算（短文档一篇就是一个片段，片段数和字符数不成比例）：按 ≈3.5 字符/token 再留约 30% 余量；
        # 每个片段等概率入选，抽多了的在全局打乱后截掉，所以各领域 token 比例的期望仍是池子的原始比例
        rate = min(1.0, budget * 4.5 / sum(stats[split]["chars"].values()))
        print(f"Sampling {split}: rate {rate:.4f}", flush=True)
        records, arrays = sample(paths[split], budget, rate, seed, tokenizer, eos_id, skip, seen)
        out[split] = write_split(args.output, split, records, arrays)
        tok = collections.Counter()
        for r, a in zip(records, arrays):
            tok[r["domain"]] += len(a)
        tot = sum(tok.values())
        pool_chars = stats[split]["chars"]
        pool_tot = sum(pool_chars.values())
        out[split]["domain_tokens"] = dict(tok.most_common())
        out[split]["sample_rate"] = rate
        for d, v in tok.most_common():
            print(f"  {d:22s} {v / tot:6.3f}  (pool chars {pool_chars.get(d, 0) / pool_tot:6.3f})", flush=True)
    metadata = {
        "format_version": 1, "corpus": "pile-uncopyrighted", "source": source, "seed": args.seed,
        "tokenizer": f"{QWEN}@{QWEN_REVISION}", "tokenizer_sha256": sha256(tok_path), "eos_id": eos_id,
        "chunk_chars": CHUNK_CHARS, "min_chunk_chars": MIN_CHUNK_CHARS, "domain_weighting": "natural",
        "requested": {"train": args.train_tokens, "eval": args.eval_tokens},
        "pool": stats, "splits": {"eval": out["eval"], "train": out["train"]},
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared data ready at {args.output}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--output", type=Path, default=Path("data/raw-pile"))
    d.add_argument("--train-bytes", type=int, default=400_000_000, help="train/00 前缀的字节数（≈3 亿 token 的池子）")
    r = sub.add_parser("prepare")
    r.add_argument("--raw", type=Path, default=Path("data/raw-pile"))
    r.add_argument("--output", type=Path, default=Path("data/prepared-pile"))
    r.add_argument("--train-tokens", type=int, default=50_000_000)
    r.add_argument("--eval-tokens", type=int, default=2_000_000)
    r.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    download(args) if args.cmd == "download" else prepare(args)


if __name__ == "__main__":
    main()
