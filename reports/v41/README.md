# V41 withdrawal: the threshold completion was invalid; see V42

**Status:** withdrawn. The V41 claim that raising the cap threshold from 5000 to
5732.3 AUD/MWh completes 24/24 nonrepresentable cells is **invalid**. The
correct result is in `reports/v42/README.md`: under the **original cap**, the
target is optimal over the full capped polytope in **30/30 cells**. No threshold
change is needed.

## 1. The strict-threshold bug

The original cap covers bands with

\[
p_b<5000.
\]

V41 used

\[
p_b<5732.35.
\]

There is no grid band between 5000 and 5732.35, so

\[
\{b:p_b<5000\}=\{b:p_b<5732.35\}.
\]

The “completed” constraint was mathematically identical to the original cap.
The band at 5732.35 remained uncapped because the comparison was strict. The
24/24 threshold result is therefore not a change in the feasible set.

## 2. The filtered-vertex bug

V41 started from the vertices of the unrestricted simplex and removed those
that violated the proposed constraint:

\[
\operatorname{vertices}(\mathcal Q)\cap\mathcal C.
\]

But

\[
\operatorname{vertices}(\mathcal Q\cap\mathcal C)
\ne
\operatorname{vertices}(\mathcal Q)\cap\mathcal C.
\]

Intersecting the simplex with a cap creates new fractional vertices, such as

\[
(0.57,0,4.43),
\]

which are not vertices of the unrestricted simplex. Filtering old vertices
misses exactly the fractional bids the completion is supposed to handle.

## 3. The deeper problem

V41 tried to make the target optimal **without** the cap by adding a new cap.
That is the wrong problem. The original cap is itself an implementable
constraint, and the target is cap-optimal by construction. The correct question
is:

> Given the cap \(R\), is the target optimal over the full constrained set
> \(\mathcal Q(R)\)?

V42 answers this exactly with an exact normal-cone LP over the vertices of the
capped polytope. Under the original cap, the answer is **yes in all 30 cells**.
The original cap is sufficient but **not minimal**: the minimal cap threshold
is only 333.21 AUD/MWh on most nonrepresentable cells and 627.04 on 2024-11
long, with the immediately lower threshold failing with positive slack. V41
raised the threshold in the wrong direction.

## 4. Corrected result

| Quantity | Value |
|---|---:|
| E15 cells | 30 |
| Base-unshielded representable | 6 (single15k) |
| Base-unshielded nonrepresentable | 24 |
| Capped-optimal under the original cap | **30/30** |
| Minimal-shield completed | **24/24** |
| Minimal thresholds | **333.21**, **627.04** AUD/MWh |
| Exact normal-cone certificate | **24/24 zero slack** |
| Threshold increase needed | **None** |

See `reports/v42/README.md` and `reports/v42/v42_separation_completion.json`.

## 5. Files

- `scripts/v41_twenty_band_completion.py` — retained as a historical,
  withdrawn implementation; do not use its completion rows.
- `reports/v41/v41_twenty_band_completion.json` — marked withdrawn; points to
  V42.
- `reports/v42/README.md` — the corrected exact normal-cone result.
