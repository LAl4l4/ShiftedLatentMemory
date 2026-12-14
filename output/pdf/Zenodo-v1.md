# Zenodo 上传信息

建议将 PDF 作为主文件，附上的 ZIP 可供读者复算统计和重编译。发布前请核对署名、贡献与授权范围。许可协议、ORCID 和 DOI 留给作者选择或填写。若实际发布日期不同，请用实际日期。

| 字段 | 建议内容 |
|---|---|
| Resource type | Publication / Preprint |
| Title | Shifted Latent Memory: Scaling Product-Key Lookup One Token Ahead |
| Creator | Li, Qiran |
| Affiliation | Independent researcher |
| Version | v1 |
| Language | English |
| Manuscript date | 2026-12-14 |
| Keywords | Shifted Latent Memory, product-key memory, sparse retrieval, conditional computation, language modeling, hierarchical parameterization |

## Description

Can a language model use a larger memory if it must choose what to fetch before seeing the current token? Shifted Latent Memory selects product-key addresses from the previous hidden state and lets the current state attend only to the selected rows. We parameterize each value as a sum over nested cells of the product-key grid, which lets us fold the trained values into a single table for lookup. On a frozen Qwen3-0.6B-Base model with 3.12 million adaptation tokens and 32 candidates per position, expanding a flat table from 64 to 65,536 rows raises validation loss by 0.66 millinats per token, while the same expansion with hierarchical values lowers it by 3.57. Separators and chunk starts account for 62.5% of this gain from expansion, and the gain on interior tokens alone is 1.29 millinats. These single-seed results measure the quality cost of choosing addresses early and leave end-to-end prefetch speedups open.

## 文件核对

- Li-2026-Shifted-Latent-Memory-v1.pdf · SHA-256 `fd6f4c4ce4fff75104405fdc672dfddc634b72b654d71e66678e1d782e7f25ad`
- Li-2026-Shifted-Latent-Memory-v1-source.zip · SHA-256 `a21b51fd8b1f4927bffe60c87990b51aea583132702cfb4c75f6b21aee03dc3d`

源码包包括 LaTeX、参考文献、图表、窗口统计和复算脚本。不含训练仓库、模型权重或语料原文。无需把这份上传说明作为附件。
