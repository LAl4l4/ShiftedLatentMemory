# Zenodo 上传信息

建议将 PDF 作为主文件，附上的 ZIP 可供读者复算统计和重编译。发布前请核对署名、贡献与授权范围。许可协议、ORCID 和 DOI 留给作者选择或填写。若实际发布日期不同，请用实际日期。

| 字段 | 建议内容 |
|---|---|
| Resource type | Publication / Preprint |
| Title | Shifted Latent Memory: Scaling Product-Key Lookup One Token Ahead |
| Creator | Li, Qiran |
| Affiliation | Independent researcher |
| Version | v1.1 |
| Language | English |
| Manuscript date | 2026-12-14 |
| Keywords | Shifted Latent Memory, product-key memory, sparse retrieval, conditional computation, language modeling, hierarchical parameterization |

## Description

A product-key memory can grow without increasing the number of rows retrieved per token, but a decoder must usually compute the current hidden state before it knows which rows to fetch. We introduce Shifted Latent Memory (SLM), which selects the rows one token in advance and uses the current state to weight their contents. Under this constraint, expanding a flat memory from 64 to 65,536 rows increases validation loss by 0.66 millinats per token on a frozen Qwen3-0.6B-Base model adapted on 3.12 million tokens. We train values as sums over nested blocks of the product-key grid, allowing rows to share updates while retaining a single table at inference. With this parameterization, the same expansion reduces loss by 3.57 millinats per token overall and by 1.29 on text away from chunk and window boundaries. At the largest size the hierarchy reduces the loss penalty for early selection by 30% in this single-seed study.

## 文件核对

- Li-2026-Shifted-Latent-Memory-v1.1.pdf · SHA-256 `a8560bbb37a19514c08425bf297d7a23b4f25f609168c55a571053da9d9e45fa`
- Li-2026-Shifted-Latent-Memory-v1.1-source.zip · SHA-256 `0ef2de3302f4477516a794275e5a9a46b59d1618b407ac276004b03d1d312924`

源码包包括 LaTeX、参考文献、图表、窗口统计和复算脚本。不含训练仓库、模型权重或语料原文。无需把这份上传说明作为附件。
