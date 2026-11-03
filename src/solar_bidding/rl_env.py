"""Gymnasium Environment for Constrained Solar-Battery Bidding in the Australian NEM.

Implements rigorous physical constraints, AEMO settlement, and multi-market execution.
Designed for controlled benchmarking of Deep Reinforcement Learning (SAC, PPO)
against Model Predictive Control (MPC) and AEMO IESS BDU bid curves.

Action Modes:
1. 'projected': Action a in [-1, 1]^2 is mathematically projected onto the
   instantaneous feasible physical polytope. Guarantees zero physical infeasibilities.
   - a[0] > 0: Charge with power min(P_max, (E_max - E) / (eta_c * dt)) * a[0]
   - a[0] < 0: Discharge with power min(P_max, E * eta_d / dt) * |a[0]|
   - a[1] in [0, 1]: Reserve enablement fraction of remaining inverter headroom.
2. 'unconstrained': Raw unconstrained action (charge, discharge, reserve) in [0, P_max].
   If infeasible under physical power/energy limits, triggers execution rejection (zero
   revenue, full curtailment penalty). Tests whether RL can learn safety without projection.
3. 'bdu_bid': Policy outputs dynamic price markups over forecast to parameterize
   a compliant AEMO 20-band BDU bid curve cleared against spot prices.
"""
from typing import Optional, Tuple, Dict, Any
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from solar_bidding.model import Battery, DT
from solar_bidding.fcas import execute_joint
from solar_bidding.bdu_bidding import (
    construct_simple_contingent_bid,
    construct_multi_band_bdu_bid,
    clear_bdu_bid,
    MARKET_CAP_2025_AUD,
    MARKET_FLOOR_AUD,
)

PRICE_NORM = 200.0  # Normalization scale for spot prices ($200/MWh)
SOLAR_NORM = 20.0   # Normalization scale for solar (20 MW)


class SolarBatteryEnv(gym.Env):
    """Gymnasium Environment for Solar + Battery Trading."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        frame: pd.DataFrame,
        battery: Battery,
        start_idx: int = 0,
        episode_length: int = 2016,
        action_mode: str = "projected",  # "projected", "unconstrained", "bdu_bid"
        terminal_value_aud: Optional[float] = None,
        reserve_limit_mw: float = 0.0,
        market_cap_aud: float = MARKET_CAP_2025_AUD,
        activation_seed: int = 1701,
    ):
        super().__init__()
        self.frame = frame.reset_index(drop=True)
        self.battery = battery
        self.start_idx = start_idx
        self.episode_length = min(episode_length, len(self.frame) - start_idx)
        self.action_mode = action_mode
        self.reserve_limit_mw = reserve_limit_mw
        self.market_cap_aud = market_cap_aud
        
        if terminal_value_aud is not None:
            self.terminal_value_aud = terminal_value_aud
        else:
            self.terminal_value_aud = float(self.frame.RRP.iloc[:max(100, start_idx)].median())

        rng = np.random.default_rng(activation_seed)
        self.activation_sequence = (rng.uniform(size=len(self.frame)) < 0.010416666666666666).astype(float)

        # Observation space:
        # 1. State of charge: E_t / E_max in [0, 1]
        # 2. Previous spot price: p_{t-1} / PRICE_NORM
        # 3. Previous reserve price: q_{t-1} / PRICE_NORM
        # 4. Current solar output: s_t / SOLAR_NORM
        # 5. Hour sin: sin(2*pi*hour/24)
        # 6. Hour cos: cos(2*pi*hour/24)
        # 7. Day of week sin: sin(2*pi*day/7)
        # 8. Day of week cos: cos(2*pi*day/7)
        # 9. Rolling 12-interval (1-hour) mean price: mean_p / PRICE_NORM
        # 10. Rolling 12-interval price standard deviation: std_p / PRICE_NORM
        self.obs_dim = 10
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

        # Action space:
        if self.action_mode == "projected":
            # a[0] in [-1, 1]: negative = discharge fraction, positive = charge fraction
            # a[1] in [0, 1]: reserve fraction of remaining headroom
            self.action_space = spaces.Box(
                low=np.array([-1.0, 0.0], dtype=np.float32),
                high=np.array([1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            )
        elif self.action_mode == "unconstrained":
            # [charge_mw, discharge_mw, reserve_mw] in [0, P_max]
            self.action_space = spaces.Box(
                low=0.0,
                high=float(self.battery.power_mw),
                shape=(3,),
                dtype=np.float32,
            )
        elif self.action_mode == "bdu_bid":
            # [target_fraction (-1 to 1), charge_markup, discharge_markup]
            self.action_space = spaces.Box(
                low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
                high=np.array([1.0, 100.0, 100.0], dtype=np.float32),
                dtype=np.float32,
            )
        else:
            raise ValueError(f"Unknown action_mode: {self.action_mode}")

        self.current_step = 0
        self.energy_mwh = self.battery.initial_mwh
        self.history = []

    def _get_obs(self) -> np.ndarray:
        t = min(len(self.frame) - 1, self.start_idx + self.current_step)
        row = self.frame.iloc[t]
        prev_p = float(self.frame.RRP.iloc[t - 1]) if t > 0 else float(row.RRP)
        prev_q = float(self.frame.RAISE6SECRRP.iloc[t - 1]) if t > 0 else float(row.RAISE6SECRRP)
        solar = float(row.solar_mw)
        
        ts = pd.to_datetime(row.timestamp) if "timestamp" in row else pd.Timestamp("2026-01-01")
        hour = ts.hour + ts.minute / 60.0
        dow = ts.dayofweek
        
        hist_p = self.frame.RRP.iloc[max(0, t - 12) : t].to_numpy() if t > 0 else np.array([prev_p])
        mean_p = float(np.mean(hist_p))
        std_p = float(np.std(hist_p)) if len(hist_p) > 1 else 0.0

        obs = np.array([
            self.energy_mwh / self.battery.capacity_mwh,
            prev_p / PRICE_NORM,
            prev_q / PRICE_NORM,
            solar / SOLAR_NORM,
            np.sin(2 * np.pi * hour / 24.0),
            np.cos(2 * np.pi * hour / 24.0),
            np.sin(2 * np.pi * dow / 7.0),
            np.cos(2 * np.pi * dow / 7.0),
            mean_p / PRICE_NORM,
            std_p / PRICE_NORM,
        ], dtype=np.float32)
        return obs

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self.current_step = 0
        self.energy_mwh = self.battery.initial_mwh
        self.history = []
        return self._get_obs(), {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        t = self.start_idx + self.current_step
        row = self.frame.iloc[t]
        actual_p = float(row.RRP)
        actual_q = float(row.RAISE6SECRRP)
        actual_solar = float(row.solar_mw)
        act = float(self.activation_sequence[t])
        
        # 1. Action Translation
        b = self.battery
        infeasible = False
        
        if self.action_mode == "projected":
            a_dir = float(np.clip(action[0], -1.0, 1.0))
            a_res = float(np.clip(action[1], 0.0, 1.0)) if self.reserve_limit_mw > 0 else 0.0
            
            # Physical energy-coupled power limits:
            avail_c = min(b.power_mw, (b.capacity_mwh - self.energy_mwh) / (b.eta_charge * DT))
            avail_d = min(b.power_mw, self.energy_mwh * b.eta_discharge / DT)
            
            if a_dir >= 0.0:
                c = a_dir * avail_c
                d = 0.0
                r = 0.0
            else:
                c = 0.0
                # When discharging, reserve headroom shares inverter rating: d + r <= P_max
                max_d = avail_d
                d = abs(a_dir) * max_d
                
                # Maximum deliverable reserve with remaining energy & power headroom
                rem_power = max(0.0, b.power_mw - d)
                rem_energy = max(0.0, (self.energy_mwh * b.eta_discharge / DT) - d)
                max_r = min(self.reserve_limit_mw, rem_power, rem_energy)
                r = a_res * max_r

            control = np.array([c, d, 0.0, self.energy_mwh, 0.0, r])
            
        elif self.action_mode == "unconstrained":
            c, d, r = float(action[0]), float(action[1]), float(action[2])
            if self.reserve_limit_mw <= 0:
                r = 0.0
            control = np.array([c, d, 0.0, self.energy_mwh, 0.0, r])

        elif self.action_mode == "bdu_bid":
            a_dir = float(np.clip(action[0], -1.0, 1.0))
            markup_c = float(max(0.0, action[1]))
            markup_d = float(max(0.0, action[2]))
            
            avail_c = min(b.power_mw, (b.capacity_mwh - self.energy_mwh) / (b.eta_charge * DT))
            avail_d = min(b.power_mw, self.energy_mwh * b.eta_discharge / DT)
            
            target_c = a_dir * avail_c if a_dir > 0 else 0.0
            target_d = abs(a_dir) * avail_d if a_dir < 0 else 0.0
            prev_p = float(self.frame.RRP.iloc[t - 1]) if t > 0 else float(row.RRP)
            
            bid = construct_simple_contingent_bid(
                target_charge_mw=target_c,
                target_discharge_mw=target_d,
                predicted_price=prev_p,
                current_energy_mwh=self.energy_mwh,
                reserve_mw=0.0,
                capacity_mwh=b.capacity_mwh,
                power_mw=b.power_mw,
                eta_charge=b.eta_charge,
                eta_discharge=b.eta_discharge,
                headroom_price_hurdle=markup_d,
                market_cap_aud=self.market_cap_aud,
            )
            cleared_c, cleared_d = clear_bdu_bid(bid, spot_price=actual_p)
            control = np.array([cleared_c, cleared_d, 0.0, self.energy_mwh, 0.0, 0.0])

        # 2. Strict Physical Execution
        try:
            res = execute_joint(
                b,
                self.energy_mwh,
                control,
                actual_p,
                actual_q,
                actual_solar,
                act,
                recourse_curtailment=True,
            )
            step_reward = float(res["reward_aud"])
            next_energy = float(res["energy_mwh"])
            # Inventory mark delta
            energy_mark_delta = self.terminal_value_aud * (next_energy - self.energy_mwh)
            total_step_value = step_reward + energy_mark_delta
            self.energy_mwh = next_energy
            res["infeasible"] = False
            self.history.append(res)
            
        except ValueError as err:
            # Physical Infeasibility penalty: zero revenue, full solar curtailment
            infeasible = True
            solar_loss = min(actual_solar, b.connection_mw) * actual_p * DT if actual_p > 0 else 0.0
            total_step_value = -100.0 - solar_loss  # Penalty
            res = {
                "energy_before_mwh": self.energy_mwh,
                "energy_mwh": self.energy_mwh,
                "charge_mw": 0.0,
                "discharge_mw": 0.0,
                "enabled_reserve_mw": 0.0,
                "reward_aud": total_step_value,
                "curtailed_mw": actual_solar,
                "degradation_aud": 0.0,
                "infeasible": True,
            }
            self.history.append(res)

        self.current_step += 1
        terminated = self.current_step >= self.episode_length
        truncated = False
        
        info = {
            "infeasible": infeasible,
            "energy_mwh": self.energy_mwh,
            "reward_aud": total_step_value,
            "timestamp": str(row.timestamp) if "timestamp" in row else str(t),
        }
        
        # Reward scaled for stable RL training (divide by $100)
        rl_reward = float(total_step_value / 100.0)
        
        return self._get_obs(), rl_reward, terminated, truncated, info
