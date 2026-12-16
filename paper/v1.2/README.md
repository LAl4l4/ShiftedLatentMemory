# Shifted Latent Memory

Qiran Li, preprint v1.2, 14 December 2026.

SLM selects rows one token ahead. SLM-H adds hierarchical values. PKM and H-PKM are the respective current-token controls with the same reader architecture. This revision reuses the original trained models and validation windows.

Table 1 reports endpoint gains and expansion effects. Table 2 covers joint scaling of training data and capacity. Appendix A gives the full capacity sweep with retention (Table 3) and the contribution of text boundaries (Table 4). Appendix B reports the pilot learning-rate comparison and level masks (Table 5). All contrasts use unrounded values.

## Building the paper

Run `tectonic -X compile main.tex` with the accompanying style files and vector figures in the current directory. The paper uses the ICML 2027 preprint option. The ICML style and bibliography files originate from the [conference distribution](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip). The bibliography style is named `icmlnat.bst` locally.

## Reproducing the analysis from the included summaries

Use Python 3 with NumPy and ReportLab. The release was checked with NumPy 2.3.5 and ReportLab 4.4.9.

```
python analysis.py
python robustness.py
python figures.py
```

- `runs.csv` contains 30 L4 evaluation records and four auxiliary RTX 4060 Laptop records. The prefix `strict` means early selection and `oracle` means causal current-token selection. Each run name gives side length and optimizer step count. The exposure sweep reuses the 64-squared early hierarchical run. All local pilot records use the prefix `local-`.
- `windows.npz` contains length-1955 vectors of window-average NLL in nats per token. All windows have 1,023 targets. Keys with the suffix `_tail` average the last 991 predictions from half-precision token loss files. The eight `abl-` vectors come from the same pilot checkpoint evaluated under different masks. Load with NumPy and allow_pickle=False.
- `analysis.py` generates `contrasts.csv` in millinats per token. Its paired percentile intervals use 4,000 resamples with NumPy seed 2026. Gains are reductions in NLL. A positive timing gap favors current selection. The post hoc comparison in Appendix A uses `early hier from 64`, `current hier from 64` and `increase in timing gap hier from 64`. Here 64 denotes the starting side length (4,096 rows). The gap change subtracts the early expansion gain from the current expansion gain on the same windows. Ablation differences are loss increases. A local pilot contrast is the improvement over the pilot flat table.
- Section 4.2 starts from the 4,096-row model shared by both sweeps. In `contrasts.csv`, `joint scaling from 64` gives the total reduction in loss. It equals the sum of `early hier from 64` (expanding memory at 381 steps) and `longer at 256` (extending training at 65,536 rows), up to rounding.
- `regions.csv` separates predictions by position. Weighted gains divide each region's loss reduction by the total evaluation token count. Differences between the weighted gains at sides 256 and 8 give Table 4. Unweighted gains use the region count.
- `retention.csv` reports 100 times the ratio of mean early gain to mean current gain at each side and for each value parameterization. In each of the 4,000 paired draws, `analysis.py` recomputes both means using the same window indices. The percentages describe validation loss gains over the frozen backbone.
- `clusters.npy` has seven rows by source document. The first counts retained interior targets. The next four give summed loss reductions in nats from expanding SLM, SLM-H, PKM and H-PKM, respectively. The last two give reductions relative to the frozen model for SLM-H and H-PKM at 65,536 rows. `robustness.py` computes the interior gains, retention and interaction in Section 4 and Appendix A. It also prints descriptive estimates by domain from `interior.csv`.
- `figures.py` rebuilds all three figures after running the analysis. The graph and diagrams are vector PDFs. No figure generation is needed to compile the manuscript.

## Provenance and scope

The experiment implementation was recorded in local Git snapshot `b2fad5a` before manuscript preparation. The Python files `extract.py`, `interior.py` and `check_fold.py` document upstream operations inside that checkout. They require the original run directories and, respectively, evaluation arrays, prepared validation tokens with offsets, or pilot checkpoints and the SLM module. The included summaries suffice for the statistical analysis without those dependencies. This is a paper and analysis supplement. It excludes the training repository, model weights, raw text, token sequences and checkpoint files.

- Backbone and tokenizer: Qwen/Qwen3-0.6B-Base at da87bfb608c14b7cf20ba1ce41287e8de496c0cd.
- Text source: monology/pile-uncopyrighted at 3be90335b66f24456a5d6659d9c8d208c0357119.
- Training token stream SHA-256: b49830f23937b206796183732c697fdcaded9ecb253311dc54e9909651af344e.
- Validation token stream SHA-256: 228bfaebebb58794971490b647d9ac07f5a55bc5d526717070d6a09062563821.
- One training seed, 42. The bootstrap captures evaluation sampling variation only. The study did not benchmark asynchronous inference.

