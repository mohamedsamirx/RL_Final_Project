import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v8_information_core import baseline_panel, forecast_metrics  # noqa: E402


def test_forecast_metrics_are_exact_for_each_column():
    panel = pd.DataFrame(
        {
            "actual_r_rp": [10.0, 12.0, 14.0, 0.0],
            "ridge_r_rp": [9.0, 13.0, 13.0, 1.0],
            "aemo_r_rp": [10.0, 12.5, 12.5, 0.5],
            "persistence_r_rp": [11.0, 11.0, 13.0, 0.0],
        }
    )
    metrics = forecast_metrics(
        panel, columns=["ridge_r_rp", "aemo_r_rp", "persistence_r_rp"]
    ).set_index("forecast")

    np.testing.assert_allclose(metrics.loc["ridge_r_rp", "n_rows"], 4)
    np.testing.assert_allclose(
        metrics.loc["ridge_r_rp", "mae_aud_mwh"],
        np.mean([1.0, 1.0, 1.0, 1.0]),
    )
    np.testing.assert_allclose(
        metrics.loc["ridge_r_rp", "rmse_aud_mwh"], np.sqrt(1.0)
    )
    np.testing.assert_allclose(metrics.loc["ridge_r_rp", "bias_aud_mwh"], 0.0)
    np.testing.assert_allclose(
        metrics.loc["aemo_r_rp", "mae_aud_mwh"], np.mean([0.0, 0.5, 1.5, 0.5])
    )
    np.testing.assert_allclose(
        metrics.loc["persistence_r_rp", "same_sign_count"], 4
    )


def test_baseline_panel_is_descriptive():
    market = pd.DataFrame(
        {
            "RRP": [10.0, 12.0],
            "solar_mw": [18.0, 20.0],
        }
    )
    trajectory = pd.DataFrame(
        {
            "reward_aud": [1200.0, 1500.0],
            "no_activation_ledger_aud": [1100.0, 1400.0],
        }
    )
    result = baseline_panel(market, trajectory).set_index("measure")
    assert np.isclose(result.loc["passive_solar", "value_aud"], 10 * 15 / 12 + 12 * 15 / 12)
    assert np.isclose(result.loc["joint_marked", "value_aud"], 2700.0)
    assert np.isclose(result.loc["joint_zero_activation", "value_aud"], 2500.0)
