# Price-contingent inventory shielding: conditional guarantees

**Status:** V22 correctness note.

## 1. Ladder

Let

\[
0<\tau_1<\tau_2<\cdots<\tau_K
\]

be price thresholds and let

\[
R_1\ge R_2\ge\cdots\ge R_K\ge0
\]

be protected inventory levels. For each threshold \(k\), the bid must satisfy

\[
\boxed{
\frac{\Delta t}{\eta_d}
\sum_{b:\,p_b<\tau_k}q_{d,b}
\le
\max(0,E_t-R_k).
}
\]

The thresholds are fixed ex ante. They are not a forecast of the clearing
price and do not change after the bid is submitted.

## 2. Conditional guarantee

**Theorem.** Fix \(k\). Suppose

1. the realized clearing price satisfies \(p_t<\tau_k\);
2. \(E_t\ge R_k\);
3. every clearing generation band is included in the sum above;
4. charging is nonnegative.

Then

\[
\boxed{E_{t+1}\ge R_k.}
\]

If \(E_t<R_k\), then the right-hand side of the row is zero, so no band below
\(\tau_k\) can discharge and \(E_{t+1}\ge E_t\).

**Proof.** Because \(p_t<\tau_k\), every band that clears has price
\(p_b\le p_t<\tau_k\). Hence every cleared band appears in the sum. The row
therefore bounds the realized ordinary discharge:

\[
\frac{d_t\Delta t}{\eta_d}
\le
\frac{\Delta t}{\eta_d}
\sum_{b:\,p_b<\tau_k}q_{d,b}
\le
E_t-R_k.
\]

With nonnegative charging,

\[
E_{t+1}
=E_t+\eta_c c_t\Delta t-\frac{d_t\Delta t}{\eta_d}
\ge E_t-(E_t-R_k)=R_k.
\]

The case \(E_t<R_k\) follows directly from the zero right-hand side.

## 3. What the ladder means

The rows are **nested sufficient conditions**. A band below a lower threshold
is also below every higher threshold, so it is subject to every corresponding
floor. The realized protection at a price can therefore be tighter than the
minimum floor guaranteed by the active row.

For example, with

\[
(\tau,R)=((500,8),(5000,4),(15000,1)),
\]

a bid that clears only bands below 500 AUD/MWh must retain at least 8 MWh; a
bid that clears a band above 500 but below 5,000 can use the additional
inventory down to the 4 MWh floor. The exact release depends on which bands
clear and on the six-band grid.

The guarantee protects **inventory**, not spike participation. It does not
require any high-price band to carry positive quantity and does not create
energy.

## 4. Scope and limits

- The guarantee is conditional on the realized price being below the relevant
  threshold.
- Above \(\tau_K\), no additional floor is guaranteed.
- The floors are fixed ex ante; this is not a learned or adaptive guarantee.
- The rows are linear and are added to the existing scenario LP, so no new
  differentiable optimizer is required.
- The theorem is a property of the bid constraints, not an empirical claim
  about market revenue.

## 5. Implementation and verification

`src/solar_bidding/scenario_lp.py` accepts

```python
reserve_ladder=[(500.0, 8.0), (5000.0, 4.0), (15000.0, 1.0)]
```

It validates strictly increasing thresholds and nonincreasing reserves, then
adds one deterministic row per threshold. `tests/test_stress_reserve.py`
checks every threshold row on a constructed bid and rejects an invalid ladder
with increasing reserves.

The V22 study in `reports/v22_pcis/README.md` compares the ladder against the
scalar reserve frontier. The V22 results are empirical; the theorem above is
the guarantee.
