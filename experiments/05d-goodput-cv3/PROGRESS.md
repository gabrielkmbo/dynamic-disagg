# Experiment 5d progress (UTC)

5b's method (two seeds × n = 1000 pooled, pass ≥ 90%, seed 2345 skipped below 80%, early stop > 20%, ladder ±0.15 ×
center within 0.4–1.6× with one bisection, co-tenancy sampler) on the series that complete the CV curves of 5b/5c,
requested by the user on 2026-12-01 to locate the 2P2D → coloc and 2P2D → 3P1D crossings. No switch criterion. Host
ee339-team-wu-yu-sun, branch jan/workload-experiments; same Python, overlays and ports as 5b/5c.

- 03:45 port (CPU): copied 5c's code; run.py, slo.py, make_traces.py, ladder.py byte-identical to 5b's. stage.py:
  series in order of value 3P1D CV 2 (center 4.5), 2P2D CV 3 (2.5), coloc CV 3 (5.2), 3P1D CV 3 (2.3), one launch
  each; hard stop for new rates 2.5 h after the first GPU launch; smoke 3P1D CV 2 r4.5 seed 1234, first 200
  requests. analyze.py: those series, CV 1–4 axis, goodput_cv_3layouts.png from 5b + 5c + 5d (read-only), no verdict.
- 03:45 **Decision:** centers interpolated in log CV from the measured crossings (coloc CV 3 from 8.36 / 3.75; 2P2D CV 3
  from 7.76 / < 0.4; 3P1D CV 3 from its CV 2 estimate and 1.50), with 3P1D CV 2 biased up to 4.5 (the log-midpoint of
  5.83 and 1.50 is 2.96, but coloc and 2P2D stayed near their CV 1 value at CV 2). `stage.py cv --dry` lists r4.5,
  r2.5, r5.2, r2.3 (seed 1234).
