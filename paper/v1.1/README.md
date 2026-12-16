# Shifted Latent Memory

Qiran Li, preprint v1.1, 14 December 2026.

This revision uses the original models and evaluation windows. Table 1 now compares the effect of expansion under the two selection times. The four columns of the full capacity sweep are available in `contrasts.csv` as the 24 entries ending in `-s381` without the local prefix. The row `timing by parameterization by expansion` compares the two differences in Table 1 before rounding. Its suffix `tail` indicates the same calculation after excluding the first 32 predictions per window.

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
- `analysis.py` generates `contrasts.csv` in millinats per token. Its paired percentile intervals use 4,000 resamples with NumPy seed 2026. All differences in the main sweep use higher values for better performance. Ablation differences are loss increases. A local pilot contrast is the improvement over the pilot flat table.
- `regions.csv` separates predictions by position. Weighted gains divide each region's loss reduction by the total evaluation token count. Differences between the weighted gains at sides 256 and 8 give Table 3. Unweighted gains use the region count.
- `clusters.npy` has three rows giving the number of retained interior targets and the summed loss reductions for flat and hierarchical expansion in nats, by source document. `interior.csv` contains the same aggregates by source domain. `robustness.py` uses these files for the interior bootstrap and subgroup comparisons.
- `figures.py` rebuilds all three figures after running the analysis. The graph and diagrams are vector PDFs. No figure generation is needed to compile the manuscript.

## Provenance and scope

The experiment implementation was recorded in local Git snapshot `b2fad5a` before manuscript preparation. The Python files `extract.py`, `interior.py` and `check_fold.py` document upstream operations inside that checkout. They require the original run directories and, respectively, evaluation arrays, prepared validation tokens with offsets, or pilot checkpoints and the SLM module. The included summaries suffice for the statistical analysis without those dependencies. This is a paper and analysis supplement. It excludes the training repository, model weights, raw text, token sequences and checkpoint files.

- Backbone and tokenizer: Qwen/Qwen3-0.6B-Base at da87bfb608c14b7cf20ba1ce41287e8de496c0cd.
- Text source: monology/pile-uncopyrighted at 3be90335b66f24456a5d6659d9c8d208c0357119.
- Training token stream SHA-256: b49830f23937b206796183732c697fdcaded9ecb253311dc54e9909651af344e.
- Validation token stream SHA-256: 228bfaebebb58794971490b647d9ac07f5a55bc5d526717070d6a09062563821.
- One training seed, 42. The bootstrap captures evaluation sampling variation only. The study did not benchmark asynchronous inference.

