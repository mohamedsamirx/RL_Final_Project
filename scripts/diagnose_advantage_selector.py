"""Shared-target fit and common-state choice diagnostics; no new policy fitting."""

from pathlib import Path
import json
import itertools
import joblib
import numpy as np
import pandas as pd
from advantage_selector_core import error_decomposition

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/advantage_selector"
REF = ROOT / "reports/expert_selector"


def main():
    c = json.loads((OUT / "run_spec.json").read_text())["config"]
    with np.load(REF / "training_data.npz") as z:
        data = {key: z[key] for key in z.files}
    x, w = data["X"], data["weight"]
    pi = c["activation_probability"]
    target = (1 - pi) * data["reward"][:, :, 0] + pi * data["reward"][:, :, 1]
    controls = data["controls"][:, :, [0, 1, 2, 5]]
    distinct = np.any(np.ptp(controls, axis=1) > 1e-7, axis=1)
    first_rows, agreement = [], []
    for seed in c["learner_seeds"]:
        for name, path in [
            ("old_myopic", REF / "models" / f"myopic_{seed}.joblib"),
            ("adv_myopic", OUT / "models" / f"adv_myopic_{seed}.joblib"),
            (
                "absolute_split_first",
                OUT / "models" / f"absolute_split_first_{seed}.joblib",
            ),
        ]:
            prediction = joblib.load(path).predict(x)
            choice = (
                prediction >= prediction.max(axis=1, keepdims=True) - 1e-9
            ).argmax(axis=1)
            regret = target.max(axis=1) - target[np.arange(len(x)), choice]
            for scope, mask in [
                ("all", np.ones(len(x), dtype=bool)),
                ("distinct_controls", distinct),
            ]:
                first_rows.append(
                    dict(
                        model=name,
                        seed=seed,
                        scope=scope,
                        states=int(mask.sum()),
                        training_one_step_hindsight_regret_aud=float(
                            np.average(regret[mask], weights=w[mask])
                            * c["reward_scale_aud"]
                        ),
                        **error_decomposition(
                            prediction[mask] * c["reward_scale_aud"],
                            target[mask] * c["reward_scale_aud"],
                            w[mask],
                        ),
                    )
                )
    for family in ["adv_fqi", "adv_myopic", "adv_no_soc", "absolute_split", "old_fqi"]:
        choices = {}
        for seed in c["learner_seeds"]:
            path = (
                REF / "models" / f"fqi_{seed}.joblib"
                if family == "old_fqi"
                else OUT / "models" / f"{family}_{seed}.joblib"
            )
            model = joblib.load(path)
            prediction = model.predict(x[:, 1:] if family == "adv_no_soc" else x)
            choices[seed] = (
                prediction >= prediction.max(axis=1, keepdims=True) - 1e-9
            ).argmax(axis=1)
        for a, b in itertools.combinations(c["learner_seeds"], 2):
            label = choices[a] != choices[b]
            actual = np.any(
                np.abs(
                    controls[np.arange(len(x)), choices[a]]
                    - controls[np.arange(len(x)), choices[b]]
                )
                > 1e-7,
                axis=1,
            )
            for scope, mask in [
                ("all", np.ones(len(x), dtype=bool)),
                ("distinct_controls", distinct),
            ]:
                agreement.append(
                    dict(
                        family=family,
                        seed_a=a,
                        seed_b=b,
                        scope=scope,
                        states=int(mask.sum()),
                        weighted_label_disagreement=float(
                            np.average(label[mask], weights=w[mask])
                        ),
                        weighted_control_disagreement=float(
                            np.average(actual[mask], weights=w[mask])
                        ),
                    )
                )
    pd.DataFrame(first_rows).to_csv(OUT / "shared_first_target_fit.csv", index=False)
    pd.DataFrame(agreement).to_csv(OUT / "common_state_disagreement.csv", index=False)
    (OUT / "diagnostic_scope.json").write_text(
        json.dumps(
            dict(
                role="Training-only descriptive diagnostics, not independent value or episode regret",
                target="Identical first Bellman update for all compared first-step models",
                weights="Original inverse origin probabilities; conditional normalization within each state subset",
                control_equality_tolerance=1e-7,
                states=len(x),
                distinct_control_states=int(distinct.sum()),
                boundary="Later methods use different bootstrapped targets. Common-state agreement does not establish better closed-loop performance.",
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        pd.DataFrame(first_rows)
        .groupby(["model", "scope"])
        .pairwise_gap_fit_mse.mean()
        .to_string()
    )


if __name__ == "__main__":
    main()
