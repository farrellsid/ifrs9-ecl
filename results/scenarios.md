# A11/A12: scenarios, weighted ECL and stress with CIs

Snapshot Mar-2019; k = 6; LGD = 0.9162; beta_ur = +0.03493 (M3, verdict 'not identified').

**Illustrative, not a bookable reserve. US unsecured consumer loans (LendingClub, issued 2007-2018, snapshot March 2019). Aggregates only; no published cell under 100 loans.**

## The four scenarios (plans/preregistration.md §2.7)

| scenario | n_loans | weight | peak_national_ur_delta_pp | reserve_usd |
|---|---|---|---|---|
| base | 912,609 | 0.4000 | 0.0000 | 1,197,208,596 |
| upside | 912,609 | 0.3000 | -0.5000 | 1,187,398,375 |
| adverse | 912,609 | 0.2000 | 3.2000 | 1,236,146,203 |
| severe | 912,609 | 0.1000 | 6.2000 | 1,273,918,756 |

Probability-weighted ECL (IFRS 9 §5.5.17), weights 40/30/20/10 (base/upside/adverse/severe, registered): **$1,209,724,067**.

The CIBC-style base/downside pair: base-only **$1,197,208,596**, downside-only (adverse) **$1,236,146,203**.

## The non-linearity gap

ECL at the single probability-weighted *path* (blend the four UR paths month by month, then price once): **$1,209,376,567**. The weighted ECL above prices each scenario separately and then blends the *money*. The gap, **$347,500**, exists because the default hazard is a non-linear (logistic) function of the UR shock: pricing the average path understates the probability-weighted loss whenever the hazard's response is convex over the range the four scenarios span. A near-zero gap would say the engine is close to linear over that range; it is not assumed to be.

## A11 weight sweep

| weight_set | n_loans | w_base | w_upside | w_adverse | w_severe | ecl_weighted_usd |
|---|---|---|---|---|---|---|
| registered_40_30_20_10 | 912,609 | 0.4000 | 0.3000 | 0.2000 | 0.1000 | 1,209,724,067 |
| equal_25_25_25_25 | 912,609 | 0.2500 | 0.2500 | 0.2500 | 0.2500 | 1,223,667,982 |
| no_upside_renormalized | 912,609 | 0.5714 | 0.0000 | 0.2857 | 0.1429 | 1,219,292,221 |
| downside_heavy_20_10_40_30 | 912,609 | 0.2000 | 0.1000 | 0.4000 | 0.3000 | 1,234,815,665 |
| base_heavy_60_20_15_5 | 912,609 | 0.6000 | 0.2000 | 0.1500 | 0.0500 | 1,204,922,701 |

The registered weights are my registered starting point, not re-opened by this sweep; the alternative sets span plausible risk-committee positions, from no credit for the upside case to a downside-heavy allocation, to show how much the number moves.

## A12: stress uplift, Severe vs Base

| beta_ur_source | beta_ur | n_loans | reserve_usd | stress_uplift_pct |
|---|---|---|---|---|
| point | 0.0349 | 912,609 | 1,273,918,756 | 6.4074 |
| ci_lo | -0.0036 | 912,609 | 1,189,668,736 | -0.6298 |
| ci_hi | 0.0734 | 912,609 | 1,364,707,028 | 13.9907 |
| m1 | -0.1204 | 912,609 | 971,562,909 | -18.8477 |
| m2 | 0.0163 | 912,609 | 1,232,293,029 | 2.9305 |

**Stress losses rise +6.4% at M3's point estimate (range -0.6% to +14.0% across M3's CR2 interval).**

G2's verdict (results/g2.json) is "not identified": M3's CR2 interval covers numbers close to zero and M5's beta sits far outside +/-50% of M3's (plans/preregistration.md §2.4). Per that section, the stress test is run at M3's CI bounds, not only at the point estimate -- the range below is the primary result, the point estimate is context.

Period-confounded references, not substitutes for the number above: using M1's beta would read -18.8%, and M2's beta +2.9%.

M1 (national UR, no state structure) and M2 (state UR + state FE, no calendar FE) are both period-confounded by construction (results/g2.json spec text): across 2007-2019, national unemployment fell for most of the panel while Lending Club's vintage mix and marketing shifted, so a rung with no calendar control reads part of that secular co-movement as the UR effect. M1's point estimate (results/g2.json) is actually negative, i.e. the naive specification says rising unemployment *lowers* default risk -- backwards, and exactly the confound §2.4 names before any fit was run. Shown here as an upper/naive reference only, never as a substitute for the M3-at-CI-bounds number above.

Labelled "relative-shock elasticity transferred to a national shock" throughout (plan wording rule, work-order.md): this is M3's state-UR coefficient (fitted on realised 2007-2019 state unemployment moves) applied to a hypothetical forward national shock it never saw fitted against. It is not a forecast of 2019-2024 loss rates, in the same sense the Fed states its own DFAST scenarios "are not forecasts".

## Training-range caveat

The Severe path's peak national shock is 6.2pp. Adding that to each state's own 2019-03 unemployment level, no state crosses 14% unemployment at the peak.

## What this does not show

- Staging is fixed at the 2019-03 snapshot (ecl.engine's registered PD-ratio and refreshed-FICO rules). Scenarios reprice the hazard; they do not restage the book under hypothetical future conditions -- §2.5 registers staging as of the snapshot, not under a scenario.
- Prepayment and EAD are identical across every scenario: only the default hazard's logit moves. The plan's macro ladder has no prepay-side term to move it with.
- Each scenario moves national unemployment only; LGD, the macro ladder's own state fixed effects, and every other engine input are held at their 2019-03 fitted values.

Written by `python -m ecl.scenarios run`.
