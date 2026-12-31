# Technical interview reference

## Project in one minute

I built a daily BTC direction forecasting pipeline to ask whether the language in financial social media improves prediction beyond market history and the fact that tweets were present. The design separates timestamp cleaning, text sentiment extraction, causal feature generation, 2023 validation, frozen 2024 scoring and an execution-aware retrospective simulation. The main result was **55.01% versus 50.42% held-out balanced accuracy** for strict FinBERT and coverage-only logistic regression. Probability log loss moved in the opposite direction. The delayed trading simulation returned **64.47% after costs**, below BTC buy-and-hold at **109.24%**, and its Sharpe of **1.48** was below market-only logistic regression's **1.70**.

## Exact dimensions and key counts

Dimensions use rows × saved columns, including a materialized index when present. The predictor width excludes that index and all outcome fields.

| Phase | Dataset or output | Recorded dimensions or count |
| --- | --- | --- |
| 1 | Pinned raw crypto Parquet | 104,379 × 46. Of these, 68,945 period records, 29,661 Bitcoin records and 26,638 source-type original nonempty records before stricter cleaning. |
| 1 | Accepted strict tweets | 17,348 × 17. 669 covered days, 427 missing days, zero excess duplicate IDs in the raw data, 1,227 normalized duplicate rows removed in 630 groups. |
| 1 | Accepted market Parquet | 1,096 × 7 including the UTC date. Zero date gaps, duplicates, missing OHLCV fields or inconsistent OHLCV rows. |
| 1.1 | Accepted retrospective tweets | 21,951 × 22. 767 covered and 329 missing days, with 4,630 collection-uncertain tweets across 100 dates. |
| 2 | Unique score tables | Three tables of 21,956 × 19. Zero failed predictions. FinBERT and CryptoBERT truncated 186 and 164 distinct inputs, respectively. |
| 2 | Tweet-level sentiment | Three strict tables at 17,348 × 42 and three retrospective tables at 21,951 × 43. The two datasets share many exact inputs and have some distinct deduplication survivors. |
| 2 | Daily sentiment | Six tables, three models by two policies, each 1,096 × 21, with 20 data columns and a date index. |
| 3 | Market features, labels, decision index | 1,096 × 11, 1,096 × 6 and 1,096 × 12, respectively. 1,095 observed labels, one unavailable final label, 20 warm-up rows, 1,075 supervised-eligible rows. |
| 3 | Predictor exports | Two coverage tables at 1,096 × 22 and 24 sentiment tables at 1,096 × 30 (2 policies × 3 methods × 4 treatments). Model widths are 10, 21 and 29. |
| 3 | Fold and sequence indices | 2,285 × 9 fold-membership rows and 3,177 × 11 sequence records. Overlapping memberships and different window lengths cause repeated endpoints. |
| 4A | Validation and selection | 365 unique target dates over four quarters of 2023. 114 distinct configurations, 560 fold/seed executions and 55,845 × 17 out-of-fold prediction rows. |
| 4B | Frozen refits and held-out predictions | 709 tabular or 680 GRU training endpoints, 366 test dates, 44 aliases, 39 distinct configurations, 63 fitted probabilistic estimators and two saved baseline rules. The sealed predictions table has 28,548 × 10 including GRU seeds. |
| 5 | Backtest | 46 strategies and benchmarks × 3 scenarios × 5 costs = 690 simulations. Daily portfolio = 251,620 × 52. Completed-trade ledger = 26,835 × 29. Each open scenario uses 364 intervals. The theoretical close-to-close diagnostic uses 366. |

Strict coverage by year was **214/365, 212/365 and 243/366**. Retrospective coverage was **312/365, 212/365 and 243/366**. The historical strict gap from Jan 7 to May 18, 2022 had 33 source-empty days, one Bitcoin-empty day and 98 days lost at the collection-time filter. It excluded 4,977 otherwise eligible records in 2022. The retrospective variant restored 98 gap days and its longest missing stretch fell to 48 days. The annual *source* coverage count of 243 in 2024 differs from the *forecast matched* count of 242 because forecast membership uses the following target bar date.

Each Phase 3 split retains **344/365/366** supervised rows for train/validation/test. The strict matched counts are **208/213/242** and the retrospective counts are **293/213/242**. The four Phase 4A tabular training populations are **344, 434, 525 and 617**, with validation counts **90, 91, 92 and 92**. Valid 7-, 14- and 30-day sequence counts in the initial training cohort are **338, 331 and 315**, respectively. GRU training restricts every candidate to the 30-day-eligible subset so sequence length cannot change the training population. [Coverage audit](../results/coverage_comparison.json) · [Sentiment audit](../results/sentiment_audit.json) · [Split summary](../results/phase3/split_summary.json) · [Training audit](../results/phase4a/training_audit.json) · [Held-out audit](../results/phase4b/test_audit.json) · [Backtest audit](../results/phase5/backtest_audit.json)

## Predictors, timing and missing data

The target for feature bar *t* is `y[t] = 1[C[t+1] > C[t]]`. The decision at the end of UTC bar *t* is exactly midnight UTC at the start of *t+1*. Training or scoring can use the label once the next bar closes. The join between predictors and outcomes follows the phase index. Forecast splits follow the target date. For example, the close and sentiment of Dec 31, 2023 feed the prediction for Jan 1, 2024 at Jan 1 00:00 UTC.

| Market predictor | Definition |
| --- | --- |
| `return_1d`, `log_return_1d` | `C[t]/C[t−1] − 1` and `ln C[t] − ln C[t−1]`. |
| `return_lag_1d`, `return_lag_2d` | Fractional returns at *t−1* and *t−2*. |
| `momentum_7d` | `C[t]/C[t−7] − 1`. |
| `rsi_14d` | `100 G/(G+L)` where *G* and *L* are trailing simple means of the positive and absolute negative parts of 14 close changes. Flat windows return 50. Gains-only and losses-only windows return 100 and 0. |
| `return_volatility_20d` | Sample standard deviation of 20 trailing fractional returns, unannualized. |
| `volume_change_1d` | `V[t]/V[t−1] − 1`, undefined for zero prior volume. |
| `price_vs_sma_7d`, `price_vs_sma_20d` | `C[t]/SMA_k[t] − 1` with full trailing 7- and 20-close windows including *t*. |

The eight numerical sentiment predictors are `mean_sentiment`, `std_sentiment`, `positive_proportion`, `negative_proportion`, `neutral_proportion`, `sentiment_change_1d`, `sentiment_mean_3d` and `sentiment_mean_7d`. Class proportions divide class counts by successful scores. One-day change requires consecutive observed means. Window means include the current day and average only observed day means equally. Standard deviation is a sample statistic and is undefined below two scores.

The 11 coverage controls are `log_tweet_count` (log1p), `source_text_missing`, `sentiment_missing`, `dispersion_missing`, `inference_failure_present`, `collection_uncertain_tweet_count`, `days_since_last_observed_sentiment`, `no_sentiment_history`, `sentiment_change_1d_missing`, `sentiment_mean_3d_missing` and `sentiment_mean_7d_missing`. Sentiment age is zero on observed dates and −1 before any observation. The common control block helps separate numerical sentiment from the presence and volume of tweets.

Treatment alternatives preserve original masks and observations. Zero fill gives a finite baseline. Limited forward fill uses the latest original value for up to three calendar days and then zero. Expanding mean uses strictly earlier original observations per feature and zero before the first observation. Native missing values let XGBoost learn missing branches. For each strict model, 427 missing daily means give 96 forward fills and 331 zero fallbacks, or 426 historical means and one cold-start zero. Retrospective uses 107 forward fills and 222 zero fallbacks, or 328 historical means and one cold-start zero. Strict and retrospective have 432 and 336 missing daily dispersions.

**Worked examples.** If the two closes are 100 and 105, the realized fractional return is 0.05, the log return is about 0.04879 and the target is up. An RSI window with mean gain 3 and mean loss 1 yields 75. Hypothetical daily FinBERT means of 0.2 and −0.4 followed by four empty days produce a limited fill of −0.4 for the first three gaps and zero for the fourth. As no original mean arrives during the gaps, each expanding-mean fill stays at −0.1. The missing-score flag remains true in both treatments. A real observed mean of zero has a false missing-score flag. [Feature dictionary](../results/phase3/feature_dictionary.json) · [Causal treatment counts](../results/phase3/missing_data_comparison.json)

## Model architecture and search

**Sentiment.** VADER 3.3.2 is a rule/lexicon system with compound cutoffs ±0.05. FinBERT is a BERT base financial sentiment classifier with label order positive, negative, neutral. CryptoBERT is a BERTweet-derived crypto classifier with bearish, neutral, bullish order. Both use softmax, and the continuous score is positive/bullish probability minus negative/bearish probability. Neural scoring was float32 inference only, with dynamic padding, 128 tokens, production MPS batch size 32 and CPU fallback batch size 16. Exact input and settings key the cache. On the accepted run, VADER took 3.56 s, FinBERT 172.09 s and CryptoBERT 154.13 s for their recorded scoring sessions. Model revisions and source licenses appear in the [research report](research_report.md#2-sentiment-inference-and-aggregation).

**Forecasting.**

- **Majority and persistence.** Majority uses eligible labels in the applicable training set and breaks ties toward class 0. Persistence uses a positive latest market return to predict up. Both provide hard classifications.
- **Logistic regression.** Linear log odds `w·x+b`, sigmoid probability, L2 penalty, LBFGS, at most 2,000 iterations, seed 42 and training-fold StandardScaler. Screen `C ∈ {0.01, 0.1, 1.0}`. Smaller C gives stronger regularization. The main FinBERT model has 29 coefficients and one intercept.
- **XGBoost.** CPU histogram learner, `binary:logistic`, log-loss evaluation, one worker, seed 42, no scaling. Fixed `min_child_weight=8`, `subsample=0.85`, `colsample_bytree=0.85`, `reg_lambda=5` and `reg_alpha=0.1`. Screen depth, learning rate and tree count tuples `(1, .04, 60)`, `(2, .04, 60)`, `(2, .02, 120)` and `(3, .03, 80)`. The selected strict XGBoost models share the first tuple. The frozen FinBERT XGBoost has 120 learned leaf scores, which count differently from neural tensor parameters.
- **GRU.** One recurrent PyTorch layer, final hidden state, dropout 0.20 and a linear one-logit head. Adam, learning rate 0.003, weight decay 0.001, BCEWithLogitsLoss and chronological batches of 64. Screen lengths 7/14/30 with hidden sizes 16/32 at eight epochs, then try 16 epochs for the winning architecture. The accepted CPU run uses two PyTorch threads. StandardScaler fits unique training-window predictor dates. The selected ensemble averages probabilities from seeds 42, 123 and 2026 before thresholding. For input width *D* and hidden width *H*, the parameter count is `3HD + 3H² + 7H + 1` including both GRU bias sets and the head. At D=29 and H=32 this gives **6,081 per fit**, or **18,243** over all three fits.

| Independent strict group | Logistic C / treatment | XGBoost treatment | GRU length / hidden / epochs / treatment |
| --- | --- | --- | --- |
| Market | 0.01 / none | none | 14 / 32 / 8 / none |
| Coverage | 0.1 / none | none | 7 / 32 / 16 / none |
| VADER | 1.0 / limited forward fill | native | 7 / 32 / 8 / zero |
| FinBERT | 1.0 / limited forward fill | zero | 7 / 32 / 8 / expanding mean |
| CryptoBERT | 0.1 / limited forward fill | expanding mean | 7 / 16 / 16 / limited forward fill |

The controlled comparison fixes each family's market-only parameters and sets sentiment treatment to zero fill. The retrospective branch reuses independent strict choices. The forecast comparison uses the fixed `p≥0.5` class threshold. Candidate budgets were at most five, seven and nine per sentiment group for logistic regression, XGBoost and GRU, respectively. All models train only on earlier targets, and alternatives are scored on the same 2023 folds. The frozen 2024 refit locks the chosen treatment, architecture, settings and seeds before unsealing outcomes. [Search configuration](../config/phase4a.yaml) · [Selections](../results/phase4a/selected_configs.json)

## Formulas and numerical examples

### BTC forecasting metrics

| Measure | Formula or interpretation |
| --- | --- |
| Accuracy | `(TP+TN)/N`. Each forecast has equal weight. |
| Balanced accuracy | `0.5 × [TP/(TP+FN) + TN/(TN+FP)]`. Each actual class has equal weight. Undefined on a one-class cohort. |
| Precision and recall | `TP/(TP+FP)` and `TP/(TP+FN)`, respectively. The implementation reports 0 for zero denominators. |
| F1 | `2TP/(2TP+FP+FN)`. The implementation reports 0 for zero denominator. |
| ROC-AUC | Fraction of positive/negative pairs correctly ranked by probability, plus half of ties. Requires both classes and scores. |
| Log loss | `−Σ[y log(p)+(1−y)log(1−p)]/N`. Increases when confident probabilities contradict outcomes. |

The primary 2024 confusion matrix is **TN 111, FP 64, FN 102, TP 89**. Its accuracy is `200/366 = 54.64%`. Balanced accuracy is `(111/175 + 89/191)/2 = 55.01%`. Predicting down on all 366 days gives `175/366 = 47.81%` accuracy and 50.00% balanced accuracy. If `p=0.6`, the single-row log loss is about 0.511 when the actual class is up and about 0.916 when it is down. Pairwise sentiment class agreement asks how often two text models assign the same sentiment category and carries no BTC labels.

The primary comparison's **+4.92 percentage points** in ordinary accuracy represents 18 extra correct predictions. Its **+4.59 points** of balanced accuracy weights class recalls equally. The paired moving-block bootstrap with 5,000 draws, seed 20241231 and blocks of 7 or 14 calendar days resamples both predictions and labels together, then applies the coverage mask if needed. This keeps the paired errors comparable and preserves nearby ordering within blocks. Seven-day and 14-day nominal intervals should be read with temporal dependence, one holdout year and multiple secondary comparisons in mind. [Statistical output](../results/phase4b/statistical_analysis.json)

### Portfolio accounting and financial metrics

For target day *d*, the theoretical interval uses closes on *d−1* and *d*. Primary delayed execution uses opens on *d+1* and *d+2*. Immediate-open sensitivity uses opens on *d* and *d+1*. Open scenarios share 364 realizable intervals and benchmark prices. Starting with cash *V*, proportional fee *c* and price *P*, the buy receives `V/[(1+c)P]` BTC. At exit price *Q*, net proceeds are `BTC×Q×(1−c)`. The terminal sale uses the same rule.

| Measure | Formula or denominator |
| --- | --- |
| Daily portfolio return | `r[i] = E[i]/E[i−1] − 1`. Marks include entry, exit or liquidation fees when applicable. |
| Cumulative gross and net return | `∏(1+r[i])−1`, applied to separate fee-free and fee-inclusive returns for the same positions. |
| Annualized geometric return | `(E[N]/E[0])^(365/N)−1`, where *N* includes cash intervals. |
| Annualized volatility and Sharpe | `sqrt(365)×sd(r)` and `sqrt(365)×mean(r)/sd(r)`. Use sample standard deviation, all days and zero risk-free rate. |
| Sortino | `sqrt(365)×mean(r)/sqrt(mean(min(r,0)^2))` with zero target and all calendar intervals in the denominator. |
| Drawdown and Calmar | Drawdown at each mark is `E[i]/running_peak[i]−1`, including initial capital in the peak. The worst value is maximum drawdown. Calmar is annualized geometric return divided by its absolute magnitude. |
| Trade win and invested-day win rates | Positive net P&L trades divided by completed trades, and positive net long intervals divided by all long intervals, respectively. |
| Exposure, duration and turnover | Long intervals divided by all intervals, mean calendar days from trade entry to exit, and sum of fee-exclusive order notional divided by equity before each order, respectively. |
| Profit factor and total costs | Sum of positive net trade P&L over absolute summed negative net trade P&L, and sum of charged proportional fees in dollars. |
| Benchmark excess return | `100×(strategy_net_return−benchmark_net_return)` in percentage points. The study fits no regression for risk-adjusted alpha. |

With $10,000, a $100 price and a 1% fee in a hand calculation, the buy spends $9,900.99 on roughly 99.0099 units plus a $99.01 fee. A final sale at $110 credits about $10,782.18 after its fee. The period made 10% gross and about 7.82% net. Two separate net changes of +10% and −10% compound to −1%. Starting at $100 and marking $120 then $90 gives −25% drawdown at the last mark. All-cash returns 0% and has undefined Sharpe because return variance is zero. With no trades, trade win rate and average holding duration are also undefined.

On the recorded delayed-open primary run at 10 bps, **20 of 46** completed trades won after fees, and **78 of 151** long intervals were profitable. Exposure was **151/364 = 41.48%**. Ending value was **$16,446.69**, annualized geometric return **64.69%**, annualized volatility **38.76%**, Sortino **2.53**, Calmar **4.01**, profit factor **1.74** and mean holding time **3.28 days**. A **54.64%** BTC direction accuracy on another interval has no direct conversion into either win rate. [Metric dictionary](../results/phase5/financial_metric_dictionary.json) · [Backtest summary](../results/phase5/backtest_summary.csv)

## Likely interview questions

**Why use a coverage-only baseline?** More posts can signal a news or volatility regime. Holding coverage controls fixed asks whether the semantic block adds information after accounting for that effect. Holding hyperparameters fixed provides another comparison. The independently tuned result reflects the full selected pipelines, including treatment and regularization.

**Why prioritise strict timestamps?** A publication timestamp can precede observation, collection or an edit. Taking the latest verified proxy reduces backdating risk. The retrospective variant gains 98 covered days but cannot verify when some posts became available. The smaller retrospective FinBERT gain shows that greater coverage alone did not strengthen the measured effect.

**Why expanding validation and a frozen test?** Chronological folds mirror the sequence of information and allow the training set to grow. Splitting by target date prevents boundary misassignment. The 2024 predictions and artifacts were hashed before scoring and the model was not changed based on its test result. The 2023 score still reflects selection on the same validation dates.

**How did you prevent leakage in scaling, imputation and sequences?** The raw feature and outcome tables are separate. Rolling and imputation operations use original history through the feature cutoff, with the expanding mean strictly prior. Prefix-invariance tests perturb later observations and verify earlier features. Scalers learn from training-fold inputs only. A GRU window ends at its decision bar. Overlapping window rows are deduplicated when fitting its scaler.

**Why logistic regression alongside XGBoost and GRU?** The compact logistic model provides a regularized linear reference. Conservative tree depth probes nonlinear effects with limited data. A small fixed-budget GRU probes whether recent trajectories add value. The short dataset and seed variation argue for modest search budgets and caution when interpreting gains.

**Was FinBERT the most accurate sentiment classifier?** The experiment did not independently label tweet sentiment. It compared rule outputs and neural classes, score correlations and downstream BTC direction utility. FinBERT's primary forecasting result is evidence about that downstream comparison only. Its documented corpora predate the sample, but the full checkpoint cutoff cannot be verified. CryptoBERT's domain training overlaps the first sample year.

**How can accuracy improve while log loss worsens?** Accuracy counts thresholded decisions. Log loss measures probability assignments and penalizes confident errors. The primary held-out results show more correct labels and a higher loss. Calibration was not fitted after observing the test.

**What negative results would you lead with?** The controlled matched bootstrap interval includes zero, retrospective FinBERT is nearly tied with coverage, XGBoost gains little, and GRU performance varies by seed. Buy-and-hold outperformed the primary delayed strategy by 44.78 points, and market-only logistic had better Sharpe. Costs materially reduced the primary strategy's return, from 80.32% gross to 13.83% net at 50 bps.

**Why simulate delayed opens if the forecast target is close-to-close?** The previous close is already known when the decision is made. The delayed approximation gives time between decision and assumed execution, and shifts the interval being traded. Immediate open tests a zero-latency boundary assumption. Daily vendor opens cannot validate live fills, and the study reuses the one held-out year for retrospective trading analysis.
