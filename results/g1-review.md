# G1 review

Reviews `results/g1.md` (the k=5 run, currently on disk -- see note below) and the `G1 k=6` /
`G1 k=5` / `M0 hazards` rows in `results/experiments.csv` (r024-r043). Plan refs: §2.1 (G1),
§2.3(a) (trigger (a)), A17 (k sensitivity).

## D9 trigger (a): did it fire?

**No.** `m0_beats_aj = 1` at both k=6 (registered) and k=5 (sensitivity) -- the seasoned M0
forecast beats the AJ-naive benchmark at every one of the 4 checkpoints, at both k (errors
0.13-0.69pp for M0 vs. 2.03-4.60pp for the AJ-naive benchmark). Trigger (a) requires M0 to lose
at **all** 4 checkpoints (the strict compound AND reading of "at 24 and 36 months, for both
vintages"); it loses at none. Nothing needs a decision on this front.

## Pass/fail per the pre-registered bars (§2.1)

**k=6, the registered k** (not currently on disk as a standalone report -- see note below):
- Portfolio bar (|pred-obs| ≤ 1.0pp at 24m and 36m, both vintages): **PASS** at all four
  checkpoints -- 0.13pp (2014/24m), 0.69pp (2014/36m), 0.51pp (2015/24m), 0.60pp (2015/36m).
- Grade A-D bar (obs/exp in [0.85,1.15]): **FAIL** at exactly one of the 16 grade x
  month x vintage cells -- grade A, 2014 vintage, 36m: obs/exp = 1.158, 0.008 outside the
  upper bound. Every other A-D cell passes, including grade A at 24m (0.978) and grade A,
  2015, both horizons (0.894, 0.993).
- **g1_pass = 0** -- fails solely on that one grade-level cell; the portfolio bar is clean.

**k=5, the sensitivity k** (the version written to `results/g1.md`):
- Portfolio bar: **FAIL** at one checkpoint -- 2014/36m = 1.10pp, 0.10pp over the bar.
  PASS at the other three (0.39, 0.62, 0.81pp).
- Grade A-D bar: **FAIL** at the same cell, worse -- grade A, 2014, 36m: obs/exp = 1.212.
- **g1_pass = 0**.

## k sensitivity (A17)

Every metric is worse at k=5 than at k=6, and by the same margin ordering at every checkpoint:
portfolio abs err grows 0.13→0.39pp (2014/24m), 0.69→1.10pp (2014/36m, crossing the bar),
0.51→0.62pp (2015/24m), 0.60→0.81pp (2015/36m); the seasoned vintage effect shifts from
-0.0993/0.0554 (2014/2015, k=6) to -0.1341/0.0395 (k=5). The single grade-level failure (grade A,
2014, 36m) is the same cell at both k, just more severe at k=5 (1.212 vs 1.158). One fewer month
in the seasoned estimation window ([5,12] vs [6,12], both inside §2.2's structural-zero floor)
makes the one-parameter vintage-effect estimate noisier, not qualitatively different: the
conclusion (G1 fails on one grade cell, trigger (a) does not fire) is robust to the k=5/k=6
choice, and k=6 -- A1's registered choice -- is also strictly the better-performing one on every
single metric reported here.

## Drift exhibit (two sentences)

At k=5, carrying the 2013 vintage's fitted default effect forward unchanged (the "unseasoned"
forecast) tracks the seasoned, vintage-specific re-estimate closely for the 2014 vintage (36m:
11.77% unseasoned vs. 11.79% seasoned) but visibly undershoots for 2015 (36m: 11.29% vs. 13.18%,
a 1.89pp gap; 24m: 7.39% vs. 8.69%, 1.3pp) -- the same direction as the grade-E finding that
motivated this check (23.3%→32.8%), just two orders of magnitude smaller at the portfolio level.
This is consistent with the grade-level pattern above: a naive vintage carry-forward would have
missed 2015's modestly higher risk the same way the unadjusted spine still misses grade A's.

## G1 fails → "PD spine with documented overlay" (§2.1): the vintage-level post-model adjustment

G1 fails at both k, so per §2.1 the project continues as a PD spine with a documented overlay,
not a trigger. Quantifying it from numbers already computed for G1 above (no new fit):

- **Direction and size, registered k=6.** The seasoned spine underpredicts cumulative default
  at *every one* of the 4 portfolio checkpoints -- obs is always above pred, never below:
  +0.13pp (2014/24m), +0.69pp (2014/36m), +0.51pp (2015/24m), +0.60pp (2015/36m). All four stay
  inside the 1.0pp bar, so no portfolio-level overlay is required to pass G1's own criterion --
  but the one-directional pattern (always low, never high) is itself worth disclosing: the
  spine has a small, consistently conservative-in-the-wrong-direction bias at the portfolio
  level, growing with horizon.
- **Where it concentrates.** The only bar failure is grade A, 2014 vintage, 36m: obs 4.81% vs.
  pred 4.15% at k=6 (obs/exp 1.158, a +15.8% relative / +0.66pp additive miss); 1.212 at k=5 (a
  larger miss on the same cell). Grades B-D are inside the bar at both horizons, both vintages,
  at both k.
- **Recommended overlay (disclosed, not fitted into M0):** a **+0.6 to +0.7pp additive add-on to
  the 36-month cumulative default forecast for grade A, 2014 and 2015 vintages**, sized directly
  from the obs-minus-pred gaps above. A uniform portfolio-wide overlay is not warranted --
  grades B-D already clear the bar, and a flat add-on large enough to fix grade A would push
  them out the other side. This is the §2.1-prescribed response to a G1 fail: a sized,
  disclosed, vintage/grade-targeted correction layered on top of the registered spine, the way a
  bank would footnote a management overlay, not a re-estimation of M0 itself.

## Note on `results/g1.md`

`ecl.g1._write_report` always writes to `results/g1.md`, regardless of k, so the two G1 runs (k=6
then k=5, same commit) left only the second (k=5) report on disk; the k=6 grade-level table was
never separately committed. I reconstructed the k=6 grade table and the signed k=6 portfolio
obs/pred gaps read-only, with `ecl.g1`'s own `estimate_seasoned_vintage_effect` /
`_grade_table` / `predicted_cif` against the already-committed `m0.pkl` (k=6) and
`cells_m0_k6.parquet`. These are the same functions `run_g1(k=6)` already called, just without
re-logging to `results/experiments.csv` or rewriting the file. No new fit, no new logged metric:
this is a read-only reconstruction of a number the k=6 run already produced and logged
(portfolio) or that is fully determined by already-committed artifacts (grade table). Numbers
above match the k=6 run's logged `abs_err_pp` values exactly, confirming the reconstruction.
