"""在拼接后的文档 token 流上取定长窗口（文档之间已有 <|endoftext|> 分隔）。写法照搬 BlockParallelLM/common/data.py。"""

import numpy as np
import torch


class TokenStream:
    def __init__(self, path, length):
        self.tokens = np.memmap(path, mode="r", dtype="<u4")
        self.length = length
        if len(self.tokens) <= 2 * length:
            raise ValueError(f"{path}: token stream too short")

    def batch(self, starts):
        return torch.from_numpy(np.stack([self.tokens[s:s + self.length] for s in starts]).astype(np.int64))

    def epoch_windows(self):
        """一个 epoch 不重叠窗口的个数（起始偏移最大时）。"""
        return (len(self.tokens) - 2 * self.length) // self.length

    def epoch_starts(self, rng):
        """无放回：随机起始偏移，切成不重叠窗口，打乱，无限循环 epoch。"""
        while True:
            offset = rng.randrange(self.length)
            starts = list(range(offset, len(self.tokens) - self.length, self.length))
            rng.shuffle(starts)
            yield from starts

    def eval_starts(self):
        """评测：从 0 开始的不重叠窗口，所有组完全相同（配对比较）。"""
        return list(range(0, len(self.tokens) - self.length + 1, self.length))
