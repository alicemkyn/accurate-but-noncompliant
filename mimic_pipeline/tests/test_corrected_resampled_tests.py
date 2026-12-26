"""Script 14: the committed JSON matches a recomputation, and the test is the corrected one."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy import stats  # noqa: E402

PIPE = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("s14", PIPE / "scripts" / "14_corrected_resampled_tests.py")
s14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s14)


def test_committed_result_is_current():
    committed = json.loads((PIPE / "results" / "corrected_resampled_tests.json").read_text())
    fresh = s14.build()
    for block in ("between_arm", "matched_control"):
        for a, b in zip(committed[block], fresh[block]):
            assert a["comparison"] == b["comparison"] and a["quantity"] == b["quantity"]
            assert a["mean_difference"] == pytest.approx(b["mean_difference"], abs=1e-12)
            assert a["p_corrected"] == pytest.approx(b["p_corrected"], rel=1e-6)


def test_correction_widens_the_standard_error():
    d = np.random.default_rng(0).normal(0.1, 1, 20)
    plain = stats.ttest_1samp(d, 0).statistic
    ratio = np.sqrt((1 / 20) / (1 / 20 + 0.3 / 0.7))
    assert s14.corrected_resampled_ttest(d)["t"] == pytest.approx(plain * ratio)


def test_test_size_matches_config():
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load((PIPE / "config.yaml").read_text())
    assert cfg["experiment"]["test_size"] == s14.TEST_SIZE
