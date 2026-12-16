# Zenodo 上传信息

沿用 v1.1 的题名与署名。以下为本地草稿，发布前请核对署名、许可协议、版本关联及实际发布日期。

| 字段 | 建议内容 |
|---|---|
| Resource type | Publication / Preprint |
| Title | Shifted Latent Memory: Scaling Product-Key Lookup One Token Ahead |
| Creator | Li, Qiran |
| Affiliation | Independent researcher |
| Version | v1.2 |
| Language | English |
| Manuscript date | 2026-12-14 |
| Keywords | Shifted Latent Memory, product-key memory, sparse retrieval, language modeling, memory scaling, hierarchical parameterization |

## Description

Shifted Latent Memory (SLM) selects 32 product-key rows one token in advance and uses the current hidden state to weight them. SLM-H shares values across addresses during training and folds into a single table for inference. In a single-seed study on frozen Qwen3-0.6B-Base with 3.12 million adaptation tokens, expanding memory from 64 to 65,536 rows increases validation loss by 0.66 millinats per token for SLM and reduces it by 3.57 for SLM-H. At 65,536 rows, SLM-H retains 79.2% of the improvement over the frozen model achieved by its current-token counterpart. The study evaluates prediction quality and leaves inference latency unmeasured.

## Version notes

This revision reuses the original trained models. It separates the cost of early selection from the return to expanding memory. Post hoc analyses examine how the timing gap changes from 4,096 to 65,536 rows and how much predictive benefit survives away from text boundaries. The source supplement includes paired bootstrap summaries for both analyses.

## 文件核对

- Li-2026-Shifted-Latent-Memory-v1.2.pdf · SHA-256 `ffbdeb1894cc0e83c1174f22dd86b49042c583b19fe14034dca5aaea46f84445`
- Li-2026-Shifted-Latent-Memory-v1.2-source.zip · SHA-256 `e0b2d43265f8de01db113d25c966fcf3e4f3a91031542c614dee362dc0c9c7fd`

源码包含 LaTeX、样式文件、参考文献、图表、汇总数据与复算脚本，不含语料、模型权重或完整训练仓库。
