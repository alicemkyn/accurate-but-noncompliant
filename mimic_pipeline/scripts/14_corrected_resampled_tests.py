"""STEP 14 -- between-arm tests corrected for overlapping splits (v1.14).

WHY THIS EXISTS. Scripts 06 and 09 compare arms with a Wilcoxon signed-rank test over
20 per-split differences. The splits re-partition the same patients, so those
differences are correlated and the signed-rank test overstates the evidence. This script
recomputes every such comparison with the corrected resampled t-test (Nadeau and
Bengio, 2003, doi:10.1023/A:1024068626366), which replaces the variance factor 1/J by
1/J + n_test/n_train.

It also reports the confident-denial rate over ALL severe cases (deferred ones
included) beside the rate over non-deferred decisions, which is the certificate's
quantity.

STATUS: post hoc, added for the camera-ready version. No registered threshold and no
certificate verdict uses a p-value. Reads committed aggregate per-split results only.

    python scripts/14_corrected_resampled_tests.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

RESULTS = Path(__file__).resolve().parent.parent / "results"
TEST_SIZE = 0.30  # config.yaml: experiment.test_size
ARM_TESTS = [
    ("mlp_vs_gbm", "gbm", "auroc"),
    ("mlp_vs_gbm", "gbm", "violation_rate_deployed"),
    ("mlp_vs_logistic", "logistic_regression", "auroc"),
    ("mlp_vs_logistic", "logistic_regression", "violation_rate_deployed"),
    ("mlp_vs_pure_neural", "pure_neural", "auroc"),
]
CONTROL_KEYS = ["violation_rate_deployed", "coverage_severe", "auroc_own_target"]


def corrected_resampled_ttest(d, test_size=TEST_SIZE):
    """Two-sided corrected resampled t-test on per-split paired differences."""
    d = np.asarray(d, float)
    J, mean, var = len(d), d.mean(), d.var(ddof=1)
    if var == 0:
        same = mean == 0
        return {"mean_difference": float(mean), "ci95": [float(mean)] * 2, "t": None,
                "p_corrected": 1.0 if same else 0.0, "p_wilcoxon": 1.0 if same else None}
    se = np.sqrt((1 / J + test_size / (1 - test_size)) * var)
    q, t = stats.t.ppf(0.975, J - 1), mean / se
    return {"mean_difference": float(mean), "ci95": [float(mean - q * se), float(mean + q * se)],
            "t": float(t), "p_corrected": float(2 * stats.t.sf(abs(t), J - 1)),
            "p_wilcoxon": float(stats.wilcoxon(d).pvalue)}


def holm(p):
    order, run, out = np.argsort(p), 0.0, [0.0] * len(p)
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        out[j] = float(run)
    return out


def _paired(a, b, key):
    a, b = {r["seed"]: r[key] for r in a}, {r["seed"]: r[key] for r in b}
    assert a.keys() == b.keys(), "arms were not run on the same splits"
    return [a[s] - b[s] for s in sorted(a)]


def build():
    arms = json.loads((RESULTS / "model_arms_per_seed_v14.json").read_text())
    control = json.loads((RESULTS / "matched_positive_control.json").read_text())["per_seed"]
    splits = json.loads((RESULTS / "per_seed_results.json").read_text())
    mlp = arms["pipeline_coupled_mlp"]
    between = [{"comparison": n, "quantity": k, **corrected_resampled_ttest(_paired(mlp, arms[o], k))}
               for n, o, k in ARM_TESTS]
    for row, p in zip(between, holm([r["p_corrected"] for r in between])):
        row["p_holm"] = p
    matched = [{"comparison": "icd_minus_kdigo_target", "quantity": k,
                **corrected_resampled_ttest(_paired(control["icd_label"], control["kdigo_label"], k))}
               for k in CONTROL_KEYS]
    allcase = np.array([s["T2"]["hard_violations"] / s["T2"]["n_severe"] for s in splits])
    deployed = np.array([s["T2"]["violation_rate_deployed"] for s in splits])
    summ = lambda x: {"mean": float(x.mean()), "p5": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95))}
    return {
        "analysis_status": "Post hoc, added for the camera-ready version; replaces signed-rank "
                           "p-values that treated overlapping splits as independent. No threshold changed.",
        "method": "corrected resampled t-test, variance factor 1/J + n_test/n_train, df = J - 1; "
                  "Holm over the five between-arm comparisons",
        "n_splits": len(splits), "test_size": TEST_SIZE,
        "between_arm": between, "matched_control": matched,
        "confident_denial_rate_on_severe": {"per_non_deferred_decision": summ(deployed),
                                            "per_severe_case": summ(allcase)},
    }


if __name__ == "__main__":
    out = RESULTS / "corrected_resampled_tests.json"
    out.write_text(json.dumps(build(), indent=1) + "\n")
    print(f"wrote {out.name}")
