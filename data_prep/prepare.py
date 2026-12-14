"""把下载好的 PubMed 分片变成训练 / 评测 token 流（Qwen3 tokenizer，文档之间用 <|endoftext|> 分隔）。

- 文档文本 = 标题 + "\\n" + 摘要；摘要短于 200 字符的丢掉。
- 评测文档来自独立分片（见 source.json）。按空白归一化后做精确去重，评测里出现过的从训练里去掉。
- 训练文档把所有训练分片合在一起，用固定 seed 打乱，按顺序取到 --train-tokens 为止；评测同理取到 --eval-tokens。
- 输出 train.bin / eval.bin（uint32 token）、*.offsets.npy（文档边界）、*.jsonl（选中文档的 PMID 和哈希）、
  metadata.json（token 的 SHA-256，用来核对 Colab 与本机数据一致）。
流程照搬 BlockParallelLM/data_prep/prepare.py。

  python -m data_prep.prepare --raw data/raw --output data/prepared
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from tokenizers import Tokenizer

from data_prep.download import sha256
from slm.model import QWEN, QWEN_REVISION

MIN_ABSTRACT_CHARS = 200


def text_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def read_docs(paths):
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                content = (row.get("content") or "").strip()
                if len(content) < MIN_ABSTRACT_CHARS:
                    continue
                title = (row.get("title") or "").strip()
                text = f"{title}\n{content}" if title else content
                yield {"pmid": row.get("PMID"), "shard": path.name, "text": text}


def take(docs, budget, tokenizer, eos_id, seed, seen):
    """固定 seed 打乱后按顺序分词；跳过已见过的重复文档；取满 budget 个 token 为止。返回 (记录, token 数组)。"""
    random.Random(seed).shuffle(docs)
    records, arrays, total = [], [], 0
    for start in range(0, len(docs), 2048):
        group = []
        for doc in docs[start:start + 2048]:
            digest = text_hash(doc["text"])
            if digest not in seen:
                seen.add(digest)
                group.append((doc, digest))
        encodings = tokenizer.encode_batch([d["text"] for d, _ in group], add_special_tokens=False)
        for (doc, digest), enc in zip(group, encodings):
            ids = np.asarray(enc.ids + [eos_id], dtype="<u4")
            records.append({"pmid": doc["pmid"], "shard": doc["shard"], "sha256": digest})
            arrays.append(ids)
            total += len(ids)
            if total >= budget:
                return records, arrays
    raise RuntimeError(f"Not enough documents: only {total:,} tokens < {budget:,}")


def write_split(output: Path, name: str, records, arrays):
    offsets = np.concatenate([[0], np.cumsum([len(a) for a in arrays])]).astype(np.int64)
    np.concatenate(arrays).tofile(output / f"{name}.bin")
    np.save(output / f"{name}.offsets.npy", offsets)
    with (output / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"{name}: {len(records):,} docs, {int(offsets[-1]):,} tokens", flush=True)
    return {"docs": len(records), "tokens": int(offsets[-1]),
            "tokens_sha256": sha256(output / f"{name}.bin"),
            "offsets_sha256": sha256(output / f"{name}.offsets.npy"),
            "selection_sha256": sha256(output / f"{name}.jsonl")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--output", type=Path, default=Path("data/prepared"))
    p.add_argument("--train-tokens", type=int, default=40_000_000)
    p.add_argument("--eval-tokens", type=int, default=2_000_000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a new/empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    source = json.loads((args.raw / "source.json").read_text(encoding="utf-8"))
    shards = {"train": [], "eval": []}
    for entry in source["files"]:
        path = args.raw / Path(entry["path"]).name
        if not path.exists() or path.stat().st_size != entry["size"]:
            raise RuntimeError(f"Missing/incomplete shard: {path}; run data_prep.download first")
        shards[entry["split"]].append(path)

    from huggingface_hub import hf_hub_download

    tok_path = Path(hf_hub_download(QWEN, "tokenizer.json", revision=QWEN_REVISION))
    tokenizer = Tokenizer.from_file(str(tok_path))
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    assert eos_id == 151643, eos_id

    seen = set()
    print("Selecting eval documents...", flush=True)
    eval_records, eval_arrays = take(list(read_docs(shards["eval"])), args.eval_tokens, tokenizer, eos_id,
                                     args.seed + 1, seen)
    print("Selecting train documents...", flush=True)
    train_records, train_arrays = take(list(read_docs(shards["train"])), args.train_tokens, tokenizer, eos_id,
                                       args.seed, seen)
    metadata = {
        "format_version": 1,
        "source": source,
        "seed": args.seed,
        "tokenizer": f"{QWEN}@{QWEN_REVISION}",
        "tokenizer_sha256": sha256(tok_path),
        "eos_id": eos_id,
        "min_abstract_chars": MIN_ABSTRACT_CHARS,
        "requested": {"train": args.train_tokens, "eval": args.eval_tokens},
        "splits": {
            "eval": write_split(args.output, "eval", eval_records, eval_arrays),
            "train": write_split(args.output, "train", train_records, train_arrays),
        },
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared data ready at {args.output}", flush=True)


if __name__ == "__main__":
    main()
