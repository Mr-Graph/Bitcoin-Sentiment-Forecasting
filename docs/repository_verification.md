# Repository verification and sharing

## Layout

```text
BTC-Sentiment-Research-V2/
├── README.md                         Project summary and entry points
├── docs/
│   ├── research_report.md             Methods, measured results and existing figures
│   ├── interview_reference.md         Dimensions, model settings and worked examples
│   ├── repository_verification.md     Structure, integrity and sharing notes
│   └── phase_history.md               Exact former README, retained locally
├── config/                            Accepted settings for Phases 1–5
├── scripts/                           Acquisition, scoring, forecasting and backtest CLIs
├── src/btc_sentiment/
│   ├── sentiment/                     Text scores and daily aggregation
│   ├── features/                      Causal features, missing values and date indices
│   ├── forecasting/                   Expanding validation and frozen selection
│   ├── holdout/                       Refit, prediction seal and 2024 scoring
│   ├── backtest/                      Execution timing, accounting and risk
│   └── *.py                           Acquisition, preprocessing and coverage audits
├── tests/                             Regression suite for Phases 1–5
├── results/                           Audits, manifests, plots and aggregate tables
│   ├── plots/                         Original data-quality figures
│   ├── phase1_1/                      Per-stage coverage and policy sensitivity
│   ├── phase2/                        Sentiment provenance and comparisons
│   ├── phase3/                        Feature dictionary and chronological splits
│   ├── phase4a/                       2023 validation and frozen configuration
│   ├── phase4b/                       Sealed 2024 holdout and statistical analysis
│   ├── phase5/                        Execution and cost sensitivity
│   └── phase6/                        Checksums, audit and local test report
├── data/                              Local snapshots, derived datasets and fitted models
├── logs/                              Local run logs
├── .cache/                            Local packages, checkpoints and prediction cache
├── .venv/ and .venv-phase2/             Local research environments
├── Phase1_Review.zip                   Original standalone review archive, retained locally
└── pyproject.toml, requirements*.txt   Packaging metadata and dependency pins
```

## Artifact and test checks

Phase 6 contains documentation and Git exclusions. The original README was copied byte-for-byte to `docs/phase_history.md`, with SHA-256 `c3f7c332eeb30edd5e2afd08f8555f9780278ec46baf1a3d1b30971ea73e1698`. The archive includes the detailed environment setup, per-phase commands, historical counts, notes and original limitations. It is excluded from sharing because the existing document contains a verbatim example from the source corpus. The report and interview guide use aggregate results and hypothetical worked examples.

The integrity check reverified the **347 earlier files** in the Phase 5 checksum ledger and **28 supplemental files**, including Phase 5 source, tests, configuration, audit and outputs, both preservation baselines and the archived README. All **14 Phase 5 output fingerprints** matched. The sealed forecasts, frozen selection, evaluation methodology, market and tweet snapshots, fitted models and backtest results were preserved. No phase runner was invoked to prepare these documents. [Phase 5 preservation baseline](../results/phase5_preservation.json) · [Phase 6 preservation baseline](../results/phase6/preservation.json)

The full existing suite passed **140 tests**, with **0 failures, 0 errors and 0 skips** in **15.05 seconds**. There were 16 non-fatal compatibility warnings from existing dependencies and an earlier timestamp test. The local XML is `results/phase6/pytest_results.xml`. Run the same checks with the existing Phase 4A environment and accepted local artifacts.

```bash
MPLCONFIGDIR=.cache/phase2/matplotlib TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  .cache/phase4a/venv/bin/python -m pytest --junitxml=results/phase6/pytest_results.xml
```

## Source terms and attribution

| Resource | Provenance and treatment for sharing |
| --- | --- |
| Financial tweets | Stephan Akkerman's Hugging Face dataset card declares MIT at the accepted revision. Individual posts are third-party content and the review did not verify redistribution rights from their authors or platform. Share citations, schema descriptions and aggregate counts. Keep raw or cleaned text, tweet IDs, examples, exclusion ledgers and the verbatim historical README local. [Dataset card](https://huggingface.co/datasets/StephanAkkerman/financial-tweets-crypto) · [Pinned acquisition audit](../results/data_audit.json) |
| Market history | BTC-USD history came from Yahoo Finance through yfinance. The downloader's documentation directs users to Yahoo's terms for the data itself. Retain the vendor snapshot locally and share the source reference and derived research summaries. [yfinance documentation](https://ranaroussi.github.io/yfinance/) |
| VADER | The upstream implementation is MIT. The project records vaderSentiment 3.3.2 and source/lexicon/emoji hashes and installs the dependency from the pinned environment. [Upstream repository](https://github.com/cjhutto/vaderSentiment) · [VADER provenance](../results/phase2/provenance/vader/provenance.json) |
| FinBERT | The pinned ProsusAI model card declares CC BY-NC-SA 4.0 for the checkpoint, with attribution, noncommercial and share-alike conditions as applicable. The ProsusAI training-code repository separately uses Apache 2.0. This project shares attribution and recorded settings, and keeps weights, tokenizer files and copied cards/configs local. [Checkpoint card](https://huggingface.co/ProsusAI/finbert) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · [Training-code license](https://github.com/ProsusAI/finBERT/blob/master/LICENSE) |
| CryptoBERT | ElKulako's pinned model card declares MIT. The checkpoint depends on a documented third-party training lineage. This project retains the checkpoint artifacts and upstream card/config copies locally and shares source attribution and recorded settings. [Pinned model repository](https://huggingface.co/ElKulako/cryptobert/tree/9e37c910fe87727cb842a9ac55c6388256fe0f15) |
| Project source | The repository has no project-level license grant. The upstream resource declarations apply to their respective resources. Public reuse terms for the project's own code are an owner decision. |

The pinned dataset and FinBERT license declarations were checked against the saved source cards and audit provenance. The public model and dataset pages provide attribution. The review does not establish permission to redistribute third-party posts or vendor data.

## Git review and publication scope

The original root `.gitignore` is checksum-protected and still excludes dataset directories, logs, environments, caches, dotenv files and common checkpoint or model formats. New nested rules keep the three largest CSV exports, exact model card and classifier config copies, historical README and machine-specific test logs local. The Phase 1 review ZIP remains intact at the repository root for the original independent review and stays outside the publication pathspec. It bundles a historical provider card, which is one reason to keep it separate from the public source and aggregate reports.

Preview publication candidates with an explicit pathspec. This command lists paths and does not modify the Git index.

```bash
git ls-files --others --exclude-standard -- \
  .gitignore README.md pyproject.toml requirements*.txt config docs scripts src tests results
```

Use that scope for packaging and review the proposed paths before staging. It omits the root review ZIP and any user-local paths outside the listed folders. The checksum ledgers intentionally reference local-only inputs and derived artifacts. A source-and-report copy can be read on its own. Exact replay and artifact-dependent tests require the accepted local snapshots, cached resources and outputs. A freshly retrieved Yahoo snapshot may have a different checksum. The original phase runners and frozen manifest describe historical reproduction and should be run in a separate working copy if the accepted outputs must remain byte-identical.
