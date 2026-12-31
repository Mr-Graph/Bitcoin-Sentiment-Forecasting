# Sentiment-Driven Bitcoin Price Direction Forecasting

Does the sentiment of financial social media posts improve next-day BTC-USD direction forecasts beyond market history and the fact that people posted? This retrospective study uses UTC daily data from 2022–2024. The primary experiment compares **strict FinBERT logistic regression** with a logistic model using the same market and tweet coverage features.

## Findings

| Strict logistic regression | 2023 validation balanced accuracy | 2024 held-out balanced accuracy | 2024 held-out accuracy | 2024 log loss |
| --- | ---: | ---: | ---: | ---: |
| Market only | 49.78% | 51.07% | 50.00% | 0.6938 |
| Market + coverage | 52.85% | 50.42% | 49.73% | 0.6957 |
| Market + coverage + FinBERT | **56.15%** | **55.01%** | **54.64%** | 0.7067 |

The independently tuned primary model gained **4.59 percentage points** in held-out balanced accuracy over coverage only. Its paired 7-day moving-block bootstrap interval was **+0.62 to +8.53 points** at a nominal 95% level over 366 dates. With shared hyperparameters the gain was +4.31 points on all dates, while the interval on the 242 matched strict covered dates included zero. The primary model's higher log loss indicates worse probability predictions by that metric. Balanced accuracy averages up- and down-class recall. Ordinary accuracy counts the fraction of all correct forecasts.

The exploratory delayed-open backtest at 10 bps per purchase or sale returned **64.47% net** for the primary model, **59.82%** for market-only logistic regression and **109.24%** for buy-and-hold over the same 364 intervals. The primary model's annualized Sharpe was **1.48**, below market-only (**1.70**) and buy-and-hold (**1.65**). Its maximum drawdown was **−16.15%**, versus **−26.18%** for buy-and-hold. Its fee-free gross return was **80.32%** and its net return at 50 bps fell to **13.83%**.

## Data and pipeline

| Stage | Method and outputs |
| --- | --- |
| 1 and 1.1 · Acquisition and cleaning | A pinned [Stephan Akkerman financial-tweets-crypto release](https://huggingface.co/datasets/StephanAkkerman/financial-tweets-crypto) supplied 104,379 raw posts. Yahoo Finance via yfinance supplied a historical BTC-USD OHLCV snapshot with 1,096 complete UTC dates. The pipeline filters Bitcoin tickers/keywords, retweets, quotes, empty or invalid records, confidently non-English posts and duplicates. Strict uses the latest applicable observed timestamp and excludes unknown collection times. Retrospective retains eligible original posts with missing collection times and flags uncertainty. The variants contain **17,348 tweets on 669 days** and **21,951 tweets on 767 days**, respectively. |
| 2 · Sentiment | VADER rules and pinned FinBERT and CryptoBERT checkpoints score text. Six daily tables retain the complete calendar and track source coverage and inference failures. Agreement measures compare sentiment methods without labeled sentiment ground truth. Bitcoin direction is a separate market outcome. |
| 3 · Features | 10 market predictors, 11 coverage and missingness controls, and eight numerical sentiment predictors per sentiment model. The canonical tables preserve missing values. Variants use zero fill with indicators, up to three days of past-only forward fill, a prior-only expanding mean, or native NaNs for XGBoost. Targets and realized returns are stored separately. |
| 4A · Chronological validation | Four expanding 2023 quarterly folds compare majority and persistence baselines, L2 logistic regression, XGBoost and a compact GRU. All selection uses pre-2024 data, with training-only scalers for logistic regression and GRU. The ablations compare market only, market + coverage, and market + the same coverage controls + each sentiment method on common dates. |
| 4B · Held-out evaluation | Frozen estimators and 2024 predictions are sealed before scoring. The analysis includes independently tuned and controlled comparisons, matched-day results on the same predictions, retrospective timestamp sensitivity, and paired 7- and 14-day block bootstrap intervals. |
| 5 · Historical simulation | Frozen UP signals hold BTC and DOWN signals hold cash. The primary scenario executes at the following day's open and marks at the next open. Immediate open assumes zero latency. The separate theoretical close-to-close diagnostic assumes access to the already observed close. All cost runs charge position changes and final liquidation. Forecast accuracy and completed-trade win rate use different outcomes and denominators. |

## Limitations

Strict coverage misses **427 of 1,096 days**, including a 132-day gap. The retrospective variant gains coverage at the cost of unverified historical collection times. The pretrained checkpoint lineage has incomplete end-to-end training cutoffs, and CryptoBERT's documented domain corpus overlaps January–June 2022. The sample is small, with 709 eligible final tabular training rows and a single held-out year. Trading results reuse that year, depend strongly on cost and execution assumptions, lag buy-and-hold, and have a lower primary Sharpe than the market-only logistic model. The historical simulation provides no independent evidence of live profitability.

## Reproduce and review

Run from the project root with the accepted local artifacts and Phase 4A environment. The recorded environment uses Python 3.9.6 on macOS ARM64. Its dependency pin is in `requirements-phase4a.txt`. The full suite needs the accepted local inputs, weights and outputs. Run the backtest command in a working copy when preserving the original Phase 5 audit and output hashes.

```bash
MPLCONFIGDIR=.cache/phase2/matplotlib TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  .cache/phase4a/venv/bin/python -m pytest

.cache/phase4a/venv/bin/python scripts/run_phase5.py
```

Source packages are in `src/btc_sentiment/`, CLI entry points in `scripts/`, pinned settings in `config/`, and audits, summary tables and figures in `results/`. The [research report](docs/research_report.md) contains figures, methodology and findings. The [interview reference](docs/interview_reference.md) gives exact dimensions, model settings and worked examples. The [repository verification and sharing notes](docs/repository_verification.md) cover test results, licensing and artifact handling. The complete chronological phase log is preserved locally as `docs/phase_history.md`, including the original environment setup and commands for every phase.
