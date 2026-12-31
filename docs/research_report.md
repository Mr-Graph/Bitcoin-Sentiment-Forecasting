# Research report · Sentiment-driven Bitcoin price direction forecasting

## Abstract

We tested whether sentiment in financial social media improves next-day BTC-USD direction forecasts after accounting for market history and tweet availability. The prespecified comparison was strict FinBERT-enhanced logistic regression against a coverage-only logistic model. After selection on four 2023 validation folds, both models were frozen and scored on 366 target dates in 2024. FinBERT improved balanced accuracy from **50.42% to 55.01%** with a nominal paired 7-day block interval of **+0.62 to +8.53 percentage points**, while log loss worsened from **0.6957 to 0.7067**. A subsequent delayed-open simulation returned **64.47% net** at 10 bps each way. It lagged passive BTC (**109.24%**) and had lower Sharpe than market-only logistic regression. The evidence supports a modest, comparison-specific thresholded forecasting gain in this sample. The execution study remains exploratory.

## 1. Inputs and availability

The research calendar is 2022-01-01 through 2024-12-31 inclusive, with 1,096 UTC dates. Social media data came from Stephan Akkerman's Hugging Face release, configuration `default`, split `train`, revision `c4b17a94a667af3da1c9ed5144f998e3a4f29966`. The study downloaded the release. Its publisher describes the collection process. BTC-USD daily OHLCV came from Yahoo Finance via yfinance, using an exclusive end date of 2025-01-01, unadjusted prices, no repair and UTC alignment. The accepted run found zero missing dates, duplicate dates, missing OHLCV values or inconsistent OHLCV rows. It records source retrieval times and hashes in the audit. Historical vendor bars can be revised. [Dataset card](https://huggingface.co/datasets/StephanAkkerman/financial-tweets-crypto) · [Market download documentation](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html) · [Acquisition audit](../results/data_audit.json)

The raw snapshot contains **104,379** records. Of these, **68,945** were created within the research period and **29,661** matched Bitcoin ticker metadata or keyword rules. The reference audit's approximately 29,699 Bitcoin records and 26,666 original nonempty tweets correspond most closely to 29,661 and 26,638 in this snapshot. The exact reference implementation and revision were unavailable. The final filtering excludes explicit or text-identified retweets and quotes, blank text, invalid or conflicting IDs, clearly irrelevant records and high-confidence non-English text. Normalized text keys check duplicates, and availability ordering determines retention. The model input preserves the financial wording, negation, punctuation and emoji. Upstream sentiment, engagement, quoted text and market annotations are outside the predictor allowlists.

- **Strict, primary.** Require a usable observed `first_posted_at` and align to the latest applicable time among creation, collection and observed edit. Reject inconsistent timestamp sequences and records whose effective timestamps fall outside the window.
- **Retrospective, sensitivity.** Apply the same cleaning with an exception for eligible original tweets with valid creation time and missing collection time. Respect observed later times and retain the unknown-collection flag. The 4,630 uncertain records that survived cleaning have no observed edit and use publication-only alignment. The actual collection times remain unknown.

| Coverage | Strict | Retrospective |
| --- | ---: | ---: |
| Final retained tweets | 17,348 | 21,951 |
| 2022 tweets / covered days | 5,485 / 214 | 10,093 / 312 |
| 2023 tweets / covered days | 6,022 / 212 | 6,017 / 212 |
| 2024 tweets / covered days | 5,841 / 243 | 5,841 / 243 |
| Covered days | 669 | 767 |
| Missing days | 427 (38.96%) | 329 (30.02%) |
| Retained tweets with unknown collection | 0 | 4,630 (21.09%) |
| Longest gap | 132 days, Jan 7–May 18, 2022 | 48 days, Dec 25, 2023–Feb 10, 2024 |

The strict collection filter excluded **4,977** otherwise eligible records, all in 2022. Within the 132-day gap, 33 days already lacked raw source records, one became empty after Bitcoin selection, and the collection-time requirement removed all remaining records on 98 days. No other filter first emptied a day within that interval. The 4,603 net increase in final tweet rows is smaller than the 4,630 uncertain records retained because availability-ordered text deduplication changes some survivors. These are stage-order-dependent attributions. [Coverage comparison](../results/coverage_comparison.json)

![Annual coverage under strict and retrospective timestamp alignment](../results/phase1_1/plots/annual_coverage_comparison.png)

## 2. Sentiment inference and aggregation

| Method | Model or rule | Score used downstream | Documented resource terms |
| --- | --- | --- | --- |
| VADER | vaderSentiment 3.3.2. Compound ≥ 0.05 is positive, ≤ −0.05 negative, otherwise neutral. | Lexicon-based compound in [−1, 1]. Positive, negative and neutral component scores are rule outputs. | MIT |
| FinBERT | ProsusAI/finbert at `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031`. Actual class order positive, negative, neutral. | Softmax probability of positive minus probability of negative. | CC BY-NC-SA 4.0 in the pinned model card |
| CryptoBERT | ElKulako/cryptobert at `9e37c910fe87727cb842a9ac55c6388256fe0f15`. Actual class order bearish, neutral, bullish. | Softmax probability of bullish minus probability of bearish. | MIT in the pinned model card |

Checkpoint labels come from the saved classifier configs. Both neural models run in evaluation and inference modes without fine-tuning, with dynamic padding, attention masks, float32, and a 128-token limit. A sampled CPU/MPS parity check preceded MPS production scoring. VADER ran on CPU. The cache keys exact model input, revision and inference settings and shares work across both policy variants. All **21,956** unique inputs per method scored successfully. FinBERT truncated 186 unique inputs (0.847%) and CryptoBERT 164 (0.747%). The daily tables use the policy alignment date. For each day with successful scores they compute arithmetic mean, sample standard deviation for at least two scores, and the number in each class divided by the successful-score count. Source count, available score count, inference failure and collection uncertainty have separate fields. Days without scores retain missing aggregates.

| Pair | Strict tweet class agreement | Strict tweet Pearson / Spearman | Strict daily Pearson / Spearman |
| --- | ---: | ---: | ---: |
| VADER / FinBERT | 40.98% | 0.331 / 0.351 | 0.342 / 0.364 |
| VADER / CryptoBERT | 31.58% | 0.092 / 0.091 | 0.190 / 0.176 |
| FinBERT / CryptoBERT | 47.03% | 0.176 / 0.193 | 0.330 / 0.348 |

The comparison uses 17,348 common strict tweets and 669 common strict scored days. Pearson correlates score magnitudes and Spearman correlates ranks. Short phrases can mix stance, sarcasm and affective vocabulary, so model disagreement is expected. The study has no independently labeled sentiment set to adjudicate those disagreements. [Sentiment audit](../results/sentiment_audit.json) · [Sentiment comparison tables](../results/sentiment_model_comparison.json)

![Strict-policy daily mean scores for the three sentiment methods](../results/phase2/plots/strict_daily_sentiment.png)

FinBERT's published lineage traces to BERT base, Reuters TRC2 (2008–2009) and Financial PhraseBank. The pinned revision is from 2026 and its complete training cutoff is unverified. CryptoBERT's published domain training includes StockTwits and Reddit within January–June 2022, overlapping the study's first training year. Exact post duplication was unmeasured. Its pinned revision is from 2025. Strict tweet alignment constrains the daily inputs, but cannot enforce historical checkpoint availability or certify training-set isolation. [FinBERT model card](https://huggingface.co/ProsusAI/finbert) · [FinBERT paper](https://arxiv.org/abs/1908.10063) · [Reuters TRC2 description](https://trec.nist.gov/data/reuters/reuters.html) · [CryptoBERT model card](https://huggingface.co/ElKulako/cryptobert) · [BERTweet model card](https://huggingface.co/vinai/bertweet-base)

## 3. Feature construction and time splits

For UTC feature bar *t*, the decision cutoff is 00:00 UTC on *t+1*. The market predictors use the completed bar and earlier history. Sentiment for bar *t* uses policy-aligned timestamps from that UTC day before the cutoff. With close *C*, the label is `1[C[t+1] > C[t]]`, tying at zero, and the separately stored fractional realized price return is `C[t+1] / C[t] − 1`. Both become observable at 00:00 UTC on *t+2*. The last row has a null outcome. Phase 3 computes 1,095 available labels and 1,075 supervised rows after the 20-day market warm-up.

| Block | Predictors |
| --- | --- |
| Market (10) | Fractional return `r[t] = C[t]/C[t−1] − 1`, log return `log C[t] − log C[t−1]`, `r[t−1]`, `r[t−2]`, 7-day momentum `C[t]/C[t−7] − 1`, 14-day RSI, trailing 20-return sample volatility, `volume[t]/volume[t−1] − 1`, `C[t]/SMA7[t] − 1` and `C[t]/SMA20[t] − 1`. |
| Coverage (11) | `log1p` of source count, no-source, no-score, no-dispersion and inference-failure flags, uncertain collection count, days since the last observed daily mean, a no-history flag and three flags for missing change, 3-day mean and 7-day mean. |
| Numerical sentiment (8) | Daily mean and sample standard deviation, positive/negative/neutral proportions, one-day change requiring both days, and 3-/7-day means of observed daily means through *t*. |

The RSI is `100 × gain/(gain + loss)` using simple means of the positive and absolute negative parts of the last 14 close changes. Flat windows return 50. Each moving average includes today and requires a full window. Dispersion is missing with fewer than two successful daily scores. Sentiment rolling averages require one observed day and weight observed days equally. Missing calendar days remain in the window. The age control is zero on an observation and −1 before the first observation.

Canonical exports retain original values and NaNs. The four candidate treatments fill numerical sentiment with zero, carry the latest original value for up to three days then fall back to zero, use the strictly prior expanding mean of original observations with a zero cold start, or retain NaNs for XGBoost. Zero is a modeling placeholder and the original masks persist. Phase 3 reruns the transforms on shorter prefixes to test causal invariance. Model fitting uses explicit allowlists that exclude targets and future returns. [Feature dictionary](../results/phase3/feature_dictionary.json) · [Missing-data comparison](../results/phase3/missing_data_comparison.json)

| Target year | Eligible rows | Matched strict | Matched retrospective | Use |
| --- | ---: | ---: | ---: | --- |
| 2022 | 344 | 208 | 293 | First training period |
| 2023 | 365 | 213 | 213 | Expanding validation |
| 2024 | 366 | 242 | 242 | Frozen held-out scoring |

Splits follow target dates, so predictors on 2023-12-31 enter the 2024 test. The four 2023 quarters use **344/90**, **434/91**, **525/92** and **617/92** training/validation rows. Training labels must have matured by the first validation cutoff. GRU windows use 7, 14 or 30 consecutive dates ending at the decision bar. Every length trains on the common 30-day-eligible endpoints. Validation or test windows may include earlier observed covariates. The matched analysis subsets the same predictions, using the accepted policy masks. [Split summary](../results/phase3/split_summary.json)

## 4. Forecasting, ablations and held-out evaluation

The study fits a fold majority baseline, direction persistence, L2 logistic regression, conservative XGBoost histogram trees and a one-layer GRU. Logistic regression fits StandardScaler on fold training rows. The GRU fits its scaler on unique days reached by training windows and uses dropout, weight decay, Adam and fixed epoch budgets. XGBoost uses the original feature scales. The staged validation sweep ranks configurations by pooled out-of-fold balanced accuracy. The GRU averages sigmoid probabilities from seeds 42, 123 and 2026. Probabilistic models predict up at `p ≥ 0.5`. The shared-hyperparameter comparison holds market-only family settings fixed and zero-fills numerical sentiment. The retrospective runs reuse strict settings. Independent tuning may change treatment or hyperparameters as well as feature block. [Candidate search](../config/phase4a.yaml) · [Frozen selections](../results/phase4a/selected_configs.json)

Phase 4A materialized only labels through 2023. Phase 4B refits on **709** eligible tabular rows or **680** common GRU endpoints and produces 366 forecasts per experiment identity. The run saved **44** experiment identities, **39** distinct configurations, **63** fitted probabilistic estimators, two baseline rules and **28,548** predictions including individual GRU seeds. It saved and verified model, scaler and prediction hashes before loading held-out labels for scoring. [Frozen refit manifest](../results/phase4b/final_model_manifest.json) · [Prediction seal](../results/phase4b/prediction_seal.json)

### 2023 pooled validation and 2024 frozen holdout

Values below are **balanced accuracy**, using common dates and independently tuned strict models. GRU rows use the three-seed ensemble. Validation has 182 up days and 183 down or tied. Holdout has 191 up and 175 down or tied.

| Model and cohort | Market only | + Coverage | + VADER | + FinBERT | + CryptoBERT |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression, 2023 validation | 49.78% | 52.85% | 53.15% | 56.15% | 53.40% |
| XGBoost, 2023 validation | 54.19% | 53.37% | 52.80% | 54.46% | 53.64% |
| GRU, 2023 validation | 49.82% | 48.48% | 49.03% | 51.76% | 49.03% |
| Logistic regression, 2024 holdout | 51.07% | 50.42% | 52.58% | 55.01% | 48.99% |
| XGBoost, 2024 holdout | 50.40% | 50.71% | 51.35% | 50.73% | 50.66% |
| GRU, 2024 holdout | 49.99% | 48.89% | 50.49% | 50.40% | 51.61% |

The majority and persistence baselines score 50.00% and 45.48% balanced accuracy in validation, and 50.00% and 47.44% in the holdout. Strict FinBERT logistic regression uses `C=1` and three-day limited forward fill. Its held-out precision is **58.17%**, positive recall **46.60%**, F1 **51.74%**, ROC-AUC **0.540** and accuracy **54.64%**. The coverage-only logistic model has accuracy **49.73%**, ROC-AUC **0.522** and lower log loss. FinBERT alone correctly predicts 40 days and coverage alone 22, giving a net 18 correct days. In the retrospective run the balanced-accuracy gap is **50.51% vs 50.47%**. XGBoost's independent strict FinBERT gain is only about **0.02 points**. The strict FinBERT GRU ensemble's three seeds score 49.66%, 51.02% and 51.68%, with a sample standard deviation of 1.03 points. Quarter-level results vary, with the primary FinBERT model slightly behind coverage in Q2. [Validation results](../results/phase4a/validation_model_comparison.csv) · [Holdout results](../results/phase4b/test_model_comparison.csv) · [Quarterly diagnostics](../results/phase4b/quarterly_test_metrics.csv)

![2023 validation versus 2024 holdout balanced accuracy](../results/phase4b/plots/validation_vs_test.png)

### Metrics and paired uncertainty

For forecast confusion counts *TP, TN, FP, FN*, accuracy is `(TP+TN)/N`, balanced accuracy is `[TP/(TP+FN)+TN/(TN+FP)]/2`, precision is `TP/(TP+FP)`, recall is `TP/(TP+FN)` and F1 is `2TP/(2TP+FP+FN)`. AUC is the probability that a random positive receives a higher score than a random negative, with half credit for ties. Binary log loss is `−mean[y log p + (1−y) log(1−p)]`. Hard baselines lack probability-specific metrics. These formulas concern BTC direction. Sentiment model agreement uses three-class sentiment predictions with no labeled ground truth.

The paired moving-block bootstrap draws 5,000 resamples with seed **20241231**. It samples overlapping, non-circular 7-day calendar blocks with replacement and concatenates and truncates to the original length. Each block carries both forecasts and their actual labels. The matched analysis applies the mask after calendar block sampling. Percentile endpoints are 2.5% and 97.5%. The 14-day analysis repeats the procedure with longer blocks. Empty matched draws invalidate both metrics and single-class draws invalidate balanced accuracy. No sample was invalid in this run.

| FinBERT minus coverage, 2024 | Accuracy difference [7-day interval] | Balanced accuracy difference [7-day interval] | Balanced accuracy 14-day interval |
| --- | ---: | ---: | ---: |
| Independent, all 366 | +4.92 [+0.82, +9.02] | +4.59 [+0.62, +8.53] | [+0.39, +8.81] |
| Independent, matched 242 | +7.44 [+1.97, +12.77] | +7.11 [+1.59, +12.48] | [+0.86, +13.02] |
| Controlled, all 366 | +4.37 [+0.82, +8.20] | +4.31 [+0.74, +8.13] | [+1.10, +7.86] |
| Controlled, matched 242 | +2.89 [−1.30, +7.14] | +2.78 [−1.55, +7.11] | [−1.25, +6.45] |

Units are percentage points, and intervals are nominal 95% intervals for these fixed predictions. Their interpretation assumes the chosen blocks capture relevant temporal dependence. They omit refitting uncertainty and regime-change risk. Secondary comparisons are exploratory and intervals are unadjusted for multiplicity. Validation estimates reflect the same dates used for selection. [Statistical analysis](../results/phase4b/statistical_analysis.json)

![Paired held-out differences and moving-block bootstrap intervals](../results/phase4b/plots/paired_confidence_intervals.png)

## 5. Execution-aware historical simulation

At 00:00 UTC on target date *d*, the saved UP class sets the desired allocation to fully invested BTC and DOWN to cash. The portfolio begins with **$10,000**, uses no leverage or shorting and applies the same position rule to every frozen configuration. The strategy maintains unchanged positions. Buy-and-hold and always-cash start with the same capital; zero cash yield and zero risk-free rate apply throughout.

| Scenario | Price path relative to *d* | Realized evaluation horizon |
| --- | --- | --- |
| Optimistic theoretical close-to-close diagnostic | Close of *d−1* to close of *d* | 366 target dates, Jan 1–Dec 31. Assumes access to the close already observed at cutoff. |
| Primary delayed open | Open of *d+1* to open of *d+2* | 364 signals, target dates Jan 1–Dec 29. Dec 30 lacks an end price. Dec 31 lacks both prices. |
| Immediate open sensitivity | Open of *d* to open of *d+1* | 364 signals, target dates Jan 2–Dec 30. Jan 1 drops for matched horizons. Dec 31 lacks an end price. Assumes zero decision-to-fill latency. |

The open scenarios and their benchmarks use identical intervals from the Jan 2 open to the Dec 31 open. The delayed holding window is shifted away from the forecast target interval. Vendor open prices are execution proxies. The snapshot contains no venue-specific fills or January 2025 open prices.

For one-way cost rate *c* and cash *V*, an all-cash buy has notional `V/(1+c)`, fee `c×V/(1+c)` and BTC quantity given by notional divided by fill price. A sale of *q* BTC at price *P* credits `qP(1−c)`. Entry and terminal liquidation incur the same fee; unchanged holdings incur none. Equity after each mark is cash plus marked BTC, net of fees. The net return is `E[i]/E[i−1]−1`. The gross counterfactual compounds identical positions at zero fees. A day in cash can show an exit cost. A terminal sale contributes its fee to the final interval.

For *N* calendar intervals, geometric annualized return is `(E[N]/E[0])^(365/N)−1` and annualized volatility is `sqrt(365) × sample_sd(r)`. Sharpe divides `sqrt(365) × mean(r)` by daily sample volatility; Sortino divides by `sqrt(mean(min(r,0)^2))`, counting all days. Drawdown is `E[i]/running_max(E)−1` with initial capital included. Calmar divides geometric annualized return by absolute maximum drawdown. Turnover sums fee-exclusive order notional divided by the equity before each order. Trade win rate counts positive after-fee trades divided by completed trades, including liquidation. Profit factor divides summed winning net P&L by absolute summed losing net P&L. Profitable invested-day rate counts positive net intervals among long intervals. Undefined ratios are blank. [Full financial metric dictionary](../results/phase5/financial_metric_dictionary.json)

| Delayed open, 10 bps each way | Gross return | Net return | Net max drawdown | Net Sharpe |
| --- | ---: | ---: | ---: | ---: |
| Strict FinBERT logistic | 80.32% | 64.47% | −16.15% | 1.48 |
| Strict market-only logistic | 77.69% | 59.82% | −15.04% | 1.70 |
| Strict coverage-only logistic | 44.38% | 33.01% | −15.90% | 1.02 |
| Strict FinBERT XGBoost | 41.14% | 31.07% | −24.46% | 0.97 |
| Strict FinBERT GRU | 51.31% | 41.36% | −16.21% | 1.16 |
| BTC buy-and-hold | 109.66% | 109.24% | −26.18% | 1.65 |
| Always cash | 0.00% | 0.00% | 0.00% | Undefined |

The primary strategy ended at **$16,446.69**, paid **$1,382.82** in fees and completed 46 trades, with 20 profitable after fees (**43.48%**). It was invested for **41.48%** of intervals and its profitable invested-day rate was **51.66%**. This is a different horizon and denominator from **54.64%** forecast accuracy. The strategy's max drawdown ran from Aug 26 to Sep 8 and had no observed recovery by the end of the delayed horizon. Performance fell from **80.32%** at no cost to **72.21%, 64.47%, 43.27% and 13.83%** at 5, 10, 25 and 50 bps. At 10 bps, the immediate-open result was **62.41%** and the theoretical close-to-close result was **71.94%**. The close-to-close result uses its full 366-interval horizon. The primary strategy trailed passive BTC by **44.78 points** in the delayed scenario. Return differences are arithmetic percentage-point gaps. [Backtest summary](../results/phase5/backtest_summary.csv) · [Cost sensitivity](../results/phase5/transaction_cost_sensitivity.csv) · [Execution sensitivity](../results/phase5/execution_sensitivity.csv)

![Equity on common delayed-open intervals at 10 bps per side](../results/phase5/plots/equity_delayed_open.png)

![Cost sensitivity of net return on delayed open execution](../results/phase5/plots/transaction_cost_sensitivity.png)

## 6. Conclusion and limitations

The held-out strict FinBERT logistic comparison supports an incremental improvement in thresholded BTC direction when added to the chosen coverage controls. The controlled matched cohort, worse log loss, weak retrospective gain, and mixed XGBoost and GRU results constrain how broadly that finding applies. Tweet coverage is incomplete and uneven across time and selected accounts. Historical collection is uncertain for the retrospective variant, and even observed collection is a proxy for access to text at a historical cutoff. The pretrained checkpoints lack independently certified end-to-end cutoffs and CryptoBERT's domain corpus overlaps the earliest sample year. The forecasting sample is small and the single year of held-out outcomes limits generalization.

The trading analysis reuses the classification holdout, assumes vendor open prices as proxies, and is sensitive to illustrative costs. Passive BTC earned substantially more, and market-only logistic regression delivered higher Sharpe. The evidence pertains to these conditions. Live profitability, venue-specific execution and performance in another market regime remain untested. See [reproduction and verification](repository_verification.md) for artifact identities, test results and sharing notes.
