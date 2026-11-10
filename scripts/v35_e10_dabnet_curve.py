"""V35 E10: is the deployed DAB-Net 20-band curve structurally exposed?

The DAB-Net head is a softmax volume allocation scaled by physical headroom.
That architecture may not contain the V33 capped-low/uncapped-high substructure:
the shape is state-independent and all bands scale with available discharge.
This script loads the deployed checkpoint, generates bids over a SOC grid on a
real event, and tests:

1. whether the normalized band shape is constant across SOC;
2. whether the bids are common-concave representable in the unshielded simplex.

If the curve is representable and the shape is constant, the deployed DAB-Net
is not exposed to the V33 gap; the gap is a property of an explicit
state-dependent cap on a value-based controller, not of the softmax curve.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from solar_bidding.dab_net import DABNet, extract_causal_features
from solar_bidding.model import Battery, DT
from v35_common import feasible, simplex_vertices

OUT = Path(__file__).resolve().parents[1] / "reports/v35"
ROOT = Path(__file__).resolve().parents[1]


def load_model() -> DABNet:
    model = DABNet(obs_dim=10, hidden_dim=128, num_bands=10)
    state = torch.load(
        ROOT / "reports/dab_net_benchmark/dab_net_weights.pt", map_location="cpu"
    )
    model.load_state_dict(state)
    model.eval()
    return model


def bids_over_soc(
    model: DABNet,
    frame: pd.DataFrame,
    t: int,
    energies: list[float],
    battery: Battery,
) -> tuple[list[np.ndarray], np.ndarray]:
    obs = extract_causal_features(frame, t)
    obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    quantities = []
    prices = None
    for energy in energies:
        e_t = torch.tensor([energy], dtype=torch.float32)
        with torch.no_grad():
            _qc, _pc, qd, pd = model.forward(
                obs_t,
                e_t,
                battery_power_mw=battery.power_mw,
                battery_capacity_mwh=battery.capacity_mwh,
                eta_charge=battery.eta_charge,
                eta_discharge=battery.eta_discharge,
                dt_hours=DT,
            )
        q = qd.squeeze(0).numpy().astype(float) * DT / battery.eta_discharge
        p = pd.squeeze(0).numpy().astype(float)
        quantities.append(q)
        if prices is None:
            prices = p
    return quantities, prices


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model()
    battery = Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.95,
        eta_discharge=0.95,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )
    frame = pd.read_csv(
        ROOT / "data/expanded/v27_events/v27_val_2024_06_calm/market.csv"
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    t = 288
    energies = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0]
    quantities, prices = bids_over_soc(model, frame, t, energies, battery)
    prices = np.asarray(prices)
    scenarios = np.array([-50.0, 50.0, 150.0, 300.0, 700.0, 1500.0, 5000.0, 15000.0])
    weights = np.ones(len(scenarios)) / len(scenarios)
    masks = (scenarios[:, None] >= prices[None, :]).astype(float)
    coeff = (weights[:, None] * masks * scenarios[:, None]).sum(axis=0)

    states = []
    vertices = []
    shapes = []
    for energy, q in zip(energies, quantities):
        q = np.maximum(q, 0.0)
        shape = q / q.sum() if q.sum() > 1e-9 else q
        shapes.append(shape.tolist())
        states.append(dict(energy=float(energy), q=q, c=coeff))
        qmax_i = min(
            battery.power_mw * DT / battery.eta_discharge,
            energy,
        )
        vertices.append(simplex_vertices(len(q), qmax_i))

    representable = feasible(
        states, vertices, masks, scenarios, weights, monotone=True
    )
    shapes_array = np.array(shapes)
    shape_range = float(np.max(np.max(shapes_array, axis=0) - np.min(shapes_array, axis=0)))
    shape_max_abs_dev = float(np.max(np.abs(shapes_array - shapes_array[0])))

    payload = dict(
        checkpoint="reports/dab_net_benchmark/dab_net_weights.pt",
        event="v27_val_2024_06_calm",
        t=t,
        energies=energies,
        prices=prices.tolist(),
        quantities=[q.tolist() for q in quantities],
        normalized_shapes=shapes,
        shape_max_abs_dev=shape_max_abs_dev,
        shape_range=shape_range,
        representable=bool(representable),
        note=(
            "Softmax head: if the normalized shape is constant and the bids are "
            "common-concave representable, the deployed DAB-Net curve is not "
            "exposed to the V33 capped-low/uncapped-high substructure."
        ),
    )
    (OUT / "v35_e10_dabnet_curve.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        json.dumps(
            {
                "representable": payload["representable"],
                "shape_max_abs_dev": payload["shape_max_abs_dev"],
                "shape_range": payload["shape_range"],
                "energy_range": [energies[0], energies[-1]],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
