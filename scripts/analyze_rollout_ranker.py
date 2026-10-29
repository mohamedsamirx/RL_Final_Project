"""Post-fit rank diagnostics on the training grid and frozen old-FQI July states."""

from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from expert_selector_core import observations
from run_expert_selector import load_block
from rollout_ranker_core import PAIRS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/rollout_ranker"


def chosen(scores):
    return (scores >= scores.max(axis=1, keepdims=True) - 1e-9).argmax(axis=1)


def cycle_flags(model, x):
    f = model.forest
    expanded = np.column_stack(
        [np.repeat(x, 6, axis=0), np.tile(np.eye(6), (len(x), 1))]
    )
    proba = f.predict_proba(expanded)
    positive = np.flatnonzero(f.classes_ == 1)
    p = proba[:, positive[0]] if len(positive) else np.zeros(len(expanded))
    p = p.reshape(len(x), 6)
    adj = np.zeros((len(x), 4, 4), dtype=bool)
    for k, (i, j) in enumerate(PAIRS):
        adj[:, i, j] = p[:, k] > 0.5
        adj[:, j, i] = p[:, k] < 0.5
    cyclic = np.zeros(len(x), dtype=bool)
    from itertools import combinations

    for i, j, k in combinations(range(4), 3):
        cyclic |= (adj[:, i, j] & adj[:, j, k] & adj[:, k, i]) | (
            adj[:, i, k] & adj[:, k, j] & adj[:, j, i]
        )
    return cyclic


def main():
    assert json.loads((OUT / "verification.json").read_text())["status"] == "passed"
    if (OUT / "rank_diagnostic_spec.json").exists():
        raise RuntimeError("Preserve completed diagnostics; refusing overwrite")
    config = json.loads((OUT / "run_spec.json").read_text())["config"]
    paths = [
        OUT / "run_spec.json",
        OUT / "model_lock.json",
        OUT / "verification.json",
        ROOT / "scripts/advantage_selector_core.py",
        ROOT / "reports/policy_tail/verification.json",
        Path(__file__),
        OUT / "training_states.npz",
        OUT / "training_states.csv",
        ROOT / "reports/policy_tail/state_tail_scores.csv",
        ROOT / "scripts/expert_selector_core.py",
        ROOT / "scripts/run_expert_selector.py",
        ROOT / "scripts/rollout_ranker_core.py",
    ]
    paths += list((OUT / "models").glob("*.joblib"))
    for family in ["fqi", "adv_fqi", "myopic"]:
        folder = "advantage_selector" if family == "adv_fqi" else "expert_selector"
        paths += [
            ROOT / f"reports/{folder}/models/{family}_{s}.joblib"
            for s in config["learner_seeds"]
        ]
    paths += [
        ROOT / config["validation"][k]
        for k in ["market", "forecast", "activation_path"]
    ]
    spec = dict(
        role="Post-fit descriptive ranking diagnostics, not training or a new independent test",
        scopes="In-sample designed training grid; common old-FQI-visited July reference states, not the new policies own state distribution",
        source_hashes={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
    )
    (OUT / "rank_diagnostic_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    with np.load(OUT / "training_states.npz") as z:
        train = {k: z[k].copy() for k in z.files}
    meta = pd.read_csv(OUT / "training_states.csv")
    july = pd.read_csv(
        ROOT / "reports/policy_tail/state_tail_scores.csv", float_precision="round_trip"
    )
    _frame, _points, _q, _mark, _paths, context, _names = load_block(
        config["validation"]
    )
    jx = observations(
        context[july.offset.to_numpy(int)], july.starting_soc_mwh.to_numpy()
    )
    experts = config["experts"]
    jy = july[[f"Q24_expected_{e}_aud" for e in experts]].to_numpy()
    models = []
    for family in config["learner_variants"]:
        for seed in config["learner_seeds"]:
            models.append((family, seed, OUT / f"models/{family}_{seed}.joblib"))
    for family in ["fqi", "adv_fqi", "myopic"]:
        folder = "advantage_selector" if family == "adv_fqi" else "expert_selector"
        for seed in config["learner_seeds"]:
            models.append(
                (family, seed, ROOT / f"reports/{folder}/models/{family}_{seed}.joblib")
            )
    rows = []
    predictions = []
    for scope, x, target, w, metadata in [
        ("training_grid", train["X"], train["Q24"], train["weight"], meta),
        ("old_fqi_visited_july", jx, jy, np.ones(len(july)), july),
    ]:
        for family, seed, path in models:
            model = joblib.load(path)
            scores = model.predict(x)
            action = chosen(scores)
            gap = target.max(axis=1) - target[np.arange(len(target)), action]
            cyclic = (
                cycle_flags(model, x)
                if hasattr(model, "forest")
                else np.zeros(len(x), bool)
            )
            masks = {"all": np.ones(len(x), bool)}
            if scope == "training_grid":
                masks["june26"] = metadata.timestamp.str.startswith(
                    "2025-06-26"
                ).to_numpy()
                masks["other_origins"] = ~masks["june26"]
                for week in metadata.week.unique():
                    masks[week] = (metadata.week == week).to_numpy()
            for stratum, mask in masks.items():
                rows.append(
                    dict(
                        scope=scope,
                        stratum=stratum,
                        model=family,
                        seed=seed,
                        states=int(mask.sum()),
                        raw_mean_gap_aud=float(gap[mask].mean()),
                        weighted_mean_gap_aud=float(
                            np.average(gap[mask], weights=w[mask])
                        ),
                        maximum_gap_aud=float(gap[mask].max()),
                        gap_over_1_count=int((gap[mask] > 1).sum()),
                        strict_pair_cycle_fraction=float(cyclic[mask].mean())
                        if hasattr(model, "forest")
                        else None,
                    )
                )
            for idx in range(len(x)):
                predictions.append(
                    dict(
                        scope=scope,
                        state_row=idx,
                        model=family,
                        seed=seed,
                        choice=int(action[idx]),
                        q24_local_gap_aud=float(gap[idx]),
                        weight=float(w[idx]),
                        strict_pair_cycle=bool(cyclic[idx])
                        if hasattr(model, "forest")
                        else None,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "rank_diagnostic_summary.csv", index=False)
    pd.DataFrame(predictions).to_csv(
        OUT / "rank_diagnostic_predictions.csv.gz", index=False, compression="gzip"
    )
    supports = []
    for family in config["learner_variants"]:
        with np.load(OUT / f"pairs/{family}.npz") as z:
            i = z["eligible_state_index"]
            w = z["weight"]
        june = meta.timestamp.str.startswith("2025-06-26").to_numpy()[i]
        supports.append(
            dict(
                model=family,
                pair_rows=len(i),
                informative_states=len(np.unique(i)),
                june26_pair_rows=int(june.sum()),
                june26_fraction_total_pair_weight=float(w[june].sum() / w.sum()),
            )
        )
    pd.DataFrame(supports).to_csv(OUT / "pair_support_summary.csv", index=False)
    print(pd.DataFrame(supports).to_string(index=False))
    print(
        pd.DataFrame(rows).query("scope=='old_fqi_visited_july'").to_string(index=False)
    )


if __name__ == "__main__":
    main()
