"""Agreement and descriptive statistics only; no classification-accuracy claims."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

CLASSES = ["negative", "neutral", "positive"]


def correlations(left, right):
    common = pd.concat([left.rename("left"), right.rename("right")], axis=1, join="inner").dropna()
    if len(common) < 2 or common.left.nunique() < 2 or common.right.nunique() < 2:
        return {"common_observations": len(common), "pearson": None, "spearman": None,
                "reason": "Insufficient observations or constant scores"}
    return {"common_observations": len(common),
            "pearson": float(pearsonr(common.left, common.right).statistic),
            "spearman": float(spearmanr(common.left, common.right).statistic)}


def score_distribution(values):
    values = values.dropna()
    if not len(values):
        return {"count": 0}
    result = {"count": len(values), "mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else None,
              "minimum": float(values.min()), "maximum": float(values.max())}
    result["quantiles"] = {str(q): float(values.quantile(q)) for q in [0.05, 0.25, 0.5, 0.75, 0.95]}
    return result


def compare_policy(policy, tweet_tables, daily_tables, output_folder):
    methods = list(tweet_tables)
    good = {method: frame.loc[frame.prediction_status.eq("success")].set_index("tweet_id", verify_integrity=True)
            for method, frame in tweet_tables.items()}
    report = {"policy": policy, "interpretation": "Agreement and score correlations, not accuracy; no independent ground-truth labels are available.",
              "methods": {}, "pairwise": {}}
    for method in methods:
        frame = good[method]
        counts = frame.predicted_class.value_counts().reindex(CLASSES, fill_value=0)
        report["methods"][method] = {
            "successful_tweets": len(frame), "failed_tweets": int(tweet_tables[method].prediction_status.eq("failed").sum()),
            "score_distribution": score_distribution(frame.sentiment_score),
            "class_counts": {key: int(value) for key, value in counts.items()},
            "class_proportions": {key: float(value / len(frame)) if len(frame) else None for key, value in counts.items()},
            "daily_mean_distribution": score_distribution(daily_tables[method].mean_sentiment),
        }
    for left, right in combinations(methods, 2):
        a, b = good[left], good[right]
        common = a.index.intersection(b.index)
        contingency = pd.crosstab(a.loc[common, "predicted_class"], b.loc[common, "predicted_class"],
                                  rownames=[left], colnames=[right]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
        report["pairwise"][left + "__" + right] = {
            "tweet_score_correlations": correlations(a.sentiment_score, b.sentiment_score),
            "class_agreement": float(a.loc[common, "predicted_class"].eq(b.loc[common, "predicted_class"]).mean()) if len(common) else None,
            "class_agreement_denominator": len(common),
            "class_contingency_rows": left, "class_contingency_columns": right,
            "class_order": CLASSES, "class_contingency_counts": contingency.to_numpy().tolist(),
            "daily_mean_correlations": correlations(daily_tables[left].mean_sentiment, daily_tables[right].mean_sentiment),
        }
    common = good[methods[0]].index
    for method in methods[1:]:
        common = common.intersection(good[method].index)
    scores = pd.DataFrame({method: good[method].loc[common, "sentiment_score"] for method in methods})
    classes = pd.DataFrame({method: good[method].loc[common, "predicted_class"] for method in methods})
    agreement = classes.nunique(axis=1).eq(1)
    report["all_three_common_successful_tweets"] = len(common)
    report["all_three_class_agreement"] = float(agreement.mean()) if len(common) else None
    metadata = good[methods[0]].loc[common, ["text_clean", "date", "language", "language_uncertain", "collection_time_uncertain"]].copy()
    metadata["word_count"] = metadata.text_clean.str.split().str.len()
    metadata["score_spread"] = scores.max(axis=1) - scores.min(axis=1)
    metadata["all_three_agree"] = agreement
    for method in methods:
        metadata[method + "_score"] = scores[method]
        metadata[method + "_class"] = classes[method]
    output_folder.mkdir(parents=True, exist_ok=True)
    disagree = metadata.loc[~agreement].sort_values("score_spread", ascending=False)
    examples = pd.concat([disagree.head(20), disagree.loc[disagree.word_count.le(5)].head(10)]).loc[lambda f: ~f.index.duplicated()]
    examples.to_csv(output_folder / (policy + "_disagreement_examples.csv"))
    report["disagreement_examples"] = {"path": str(output_folder / (policy + "_disagreement_examples.csv")),
                                        "count": len(examples), "selection": "Largest score spread plus short disagreements; examples are not ground-truth errors"}
    short = metadata.word_count.le(5)
    uncertain = metadata.language_uncertain
    report["short_and_uncertain_text"] = {
        "short_definition": "Five or fewer whitespace-delimited words; descriptive subgroup only",
        "short_common_tweets": int(short.sum()),
        "short_class_agreement": float(agreement.loc[short].mean()) if short.any() else None,
        "language_uncertain_common_tweets": int(uncertain.sum()),
        "language_uncertain_class_agreement": float(agreement.loc[uncertain].mean()) if uncertain.any() else None,
        "handling": "All accepted short/uncertain texts are scored without invented context, deletion or relabeling. VADER may lack crypto vocabulary; FinBERT differs from tweet language; CryptoBERT has temporal overlap. Disagreement does not establish an error.",
    }
    return report
