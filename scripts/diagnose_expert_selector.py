"""Post-outcome score-scale diagnostics; no fitting or policy selection."""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/expert_selector"


def main():
    assert json.loads((OUT / "verification.json").read_text())["status"] == "passed"
    c = json.loads((OUT / "run_spec.json").read_text())["config"]
    with np.load(OUT / "training_data.npz") as z:
        x, weights, controls = z["X"], z["weight"], z["controls"]
    distinct = np.any(np.ptp(controls[:, :, [0, 1, 2, 5]], axis=1) > 1e-7, axis=1)
    rows = []
    for variant in c["learner_variants"]:
        for seed in c["learner_seeds"]:
            model = joblib.load(OUT / "models" / f"{variant}_{seed}.joblib")
            scores = (
                model.predict(x[:, 1:] if variant == "no_soc" else x)
                * c["reward_scale_aud"]
            )
            for scope, mask in [
                ("all_training_states", np.ones(len(x), dtype=bool)),
                ("distinct_first_controls", distinct),
            ]:
                q = scores[mask]
                w = weights[mask]
                common = q.mean(axis=1)
                advantage = q - common[:, None]
                centered = q - np.average(q, axis=0, weights=w)
                total = float(np.average(np.mean(centered**2, axis=1), weights=w))
                common_variance = float(
                    np.average((common - np.average(common, weights=w)) ** 2, weights=w)
                )
                advantage_variance = float(
                    np.average(
                        np.mean(
                            (advantage - np.average(advantage, axis=0, weights=w)) ** 2,
                            axis=1,
                        ),
                        weights=w,
                    )
                )
                np.testing.assert_allclose(
                    total, common_variance + advantage_variance, rtol=1e-12, atol=1e-6
                )
                ordered = np.sort(q, axis=1)
                rows.append(
                    dict(
                        variant=variant,
                        seed=seed,
                        scope=scope,
                        states=int(mask.sum()),
                        weighted_total_score_variance=total,
                        weighted_common_score_variance=common_variance,
                        weighted_advantage_variance=advantage_variance,
                        advantage_fraction_of_score_variance=advantage_variance / total
                        if total
                        else 0.0,
                        median_unweighted_predicted_gap_aud=float(
                            np.median(ordered[:, -1] - ordered[:, -2])
                        ),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "score_scale_diagnostics.csv", index=False)
    (OUT / "score_scale_diagnostics_scope.json").write_text(
        json.dumps(
            dict(
                role="Post-outcome description of saved model predictions, not target error or a new selector",
                weights="Original inverse origin inclusion probabilities; variances centered across states",
                distinct_first_control_threshold=1e-7,
                distinct_state_count=int(distinct.sum()),
                total_states=len(x),
                boundary="Common predicted variation is not evidence of the unique cause of policy error; no new method fitted",
            ),
            indent=2,
        )
        + "\n"
    )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
