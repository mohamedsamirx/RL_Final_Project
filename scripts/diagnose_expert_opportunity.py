"""Post-outcome read-only probe of frozen successor inventory sensitivity."""

from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/expert_opportunity"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if (OUT / "continuation_probe_spec.json").exists():
        raise RuntimeError("Preserve completed post-hoc probe; refusing overwrite")
    assert (OUT / "COMPLETE.json").exists()
    c = json.loads((ROOT / "configs/expert_selector.json").read_text())
    paths = [
        Path(__file__),
        OUT / "proposals.csv",
        OUT / "state_gaps.csv",
        ROOT / "configs/expert_selector.json",
    ]
    for seed in c["learner_seeds"]:
        paths += [
            ROOT / f"reports/expert_selector/models/fqi_{seed}.joblib",
            ROOT / f"reports/advantage_selector/models/adv_fqi_{seed}.joblib",
        ]
    spec = dict(
        role="Post-outcome exploratory read-only probe motivated by flat candidate continuation in the completed V5 output",
        selection="All sampled successor contexts, deduplicated by forest seed and offset; original nine SOC grid values",
        scope="No policy fitting, chronological test, or claim that flatness explains the whole return difference",
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
        energy_grid_mwh=c["energy_grid_mwh"],
    )
    (OUT / "continuation_probe_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    p = pd.read_csv(OUT / "proposals.csv", float_precision="round_trip")
    local = []
    for sid, part in p.groupby("sample_id", sort=True):
        row = dict(
            sample_id=sid,
            model_seed=int(part.model_seed.iloc[0]),
            offset=int(part.offset.iloc[0]),
        )
        for family in ["fqi", "adv"]:
            for branch in ["no_call", "full_call", "realized"]:
                x = part[f"{family}_next_{branch}_max_scaled"].to_numpy() * 100
                row[f"{family}_{branch}_candidate_span_aud"] = float(np.ptp(x))
            no = part[f"{family}_next_no_call_max_scaled"].to_numpy()
            call = part[f"{family}_next_full_call_max_scaled"].to_numpy()
            row[f"{family}_expected_candidate_span_aud"] = float(
                np.ptp(
                    (
                        (1 - c["activation_probability"]) * no
                        + c["activation_probability"] * call
                    )
                    * 100
                )
            )
            row[f"{family}_all_candidate_branch_span_aud"] = float(
                np.ptp(np.r_[no, call] * 100)
            )
        local.append(row)
    pd.DataFrame(local).to_csv(OUT / "continuation_candidate_spans.csv", index=False)
    contexts = p.drop_duplicates(["model_seed", "offset"]).sort_values(
        ["model_seed", "offset"]
    )
    columns = sorted(x for x in p.columns if x.startswith("next_context_"))
    energies = np.asarray(c["energy_grid_mwh"], float)
    records, ranges = [], []
    for seed in c["learner_seeds"]:
        part = contexts[contexts.model_seed == seed]
        context = part[columns].to_numpy()
        x = np.concatenate(
            [
                np.broadcast_to(
                    (energies / 20)[None, :, None], (len(part), len(energies), 1)
                ),
                np.broadcast_to(
                    context[:, None, :], (len(part), len(energies), len(columns))
                ),
            ],
            axis=2,
        ).reshape(-1, len(columns) + 1)
        for family, path in [
            ("fqi", ROOT / f"reports/expert_selector/models/fqi_{seed}.joblib"),
            ("adv", ROOT / f"reports/advantage_selector/models/adv_fqi_{seed}.joblib"),
        ]:
            scores = (
                joblib.load(path).predict(x).reshape(len(part), len(energies), 4) * 100
            )
            for i, (_, row) in enumerate(part.iterrows()):
                ranges.append(
                    dict(
                        model_seed=seed,
                        offset=int(row.offset),
                        family=family,
                        max_value_soc_grid_span_aud=float(
                            np.ptp(scores[i].max(axis=1))
                        ),
                        largest_action_head_soc_grid_span_aud=float(
                            np.ptp(scores[i], axis=0).max()
                        ),
                    )
                )
                for j, energy in enumerate(energies):
                    records.append(
                        dict(
                            model_seed=seed,
                            offset=int(row.offset),
                            family=family,
                            successor_soc_mwh=energy,
                            maximum_q_aud=float(scores[i, j].max()),
                            **{
                                f"q_{k}_aud": float(v)
                                for k, v in enumerate(scores[i, j])
                            },
                        )
                    )
    pd.DataFrame(records).to_csv(OUT / "continuation_soc_grid.csv", index=False)
    ranges = pd.DataFrame(ranges)
    ranges.to_csv(OUT / "continuation_soc_grid_spans.csv", index=False)
    summary = dict(
        role=spec["role"],
        local_states=len(local),
        unique_seed_contexts=len(contexts),
        grid_predictions=len(records),
        grid_families={},
    )
    for family, part in ranges.groupby("family"):
        summary["grid_families"][family] = dict(
            contexts=len(part),
            exactly_flat_maximum_contexts=int(
                (part.max_value_soc_grid_span_aud == 0).sum()
            ),
            exactly_flat_all_heads_contexts=int(
                (part.largest_action_head_soc_grid_span_aud == 0).sum()
            ),
            maximum_q_span_aud=float(part.max_value_soc_grid_span_aud.max()),
            median_q_span_aud=float(part.max_value_soc_grid_span_aud.median()),
        )
    (OUT / "continuation_probe_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    assert all(digest(ROOT / p) == h for p, h in spec["source_hashes"].items())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
