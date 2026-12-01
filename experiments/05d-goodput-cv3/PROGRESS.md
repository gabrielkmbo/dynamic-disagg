# Experiment 5d progress (UTC)

5b's method (two seeds × n = 1000 pooled, pass ≥ 90%, seed 2345 skipped below 80%, early stop > 20%, ladder ±0.15 ×
center within 0.4–1.6× with one bisection, co-tenancy sampler) on the series that complete the CV curves of 5b/5c,
requested by the user on 2026-12-01 to locate the 2P2D → coloc and 2P2D → 3P1D crossings. No switch criterion. Host
ee339-team-wu-yu-sun, branch jan/workload-experiments; same Python, overlays and ports as 5b/5c.

- 04:24 port (CPU): copied 5c's code; run.py, slo.py, make_traces.py, ladder.py byte-identical to 5b's. stage.py:
  series in order of value 3P1D CV 2 (center 4.5), 2P2D CV 3 (2.5), coloc CV 3 (5.2), 3P1D CV 3 (2.3), one launch
  each; hard stop for new rates 2.5 h after the first GPU launch; smoke 3P1D CV 2 r4.5 seed 1234, first 200
  requests. analyze.py: those series, CV 1–4 axis, goodput_cv_3layouts.png from 5b + 5c + 5d (read-only), no verdict.
- 04:24 **Decision:** centers interpolated in log CV from the measured crossings (coloc CV 3 from 8.36 / 3.75; 2P2D CV 3
  from 7.76 / < 0.4; 3P1D CV 3 from its CV 2 estimate and 1.50), with 3P1D CV 2 biased up to 4.5 (the log-midpoint of
  5.83 and 1.50 is 2.96, but coloc and 2P2D stayed near their CV 1 value at CV 2). `stage.py cv --dry` lists r4.5,
  r2.5, r5.2, r2.3 (seed 1234).
- 04:25 first GPU launch: no new rate starts after 06:55 UTC
- 04:25 smoke_3p1d_cv2 launch: next {2: (4.5, 1234)}
- 04:26 smoke_3p1d_cv2 exit 0
smoke header 3p1d 2 1234 cd9d679e 15d88de3 samples 2 foreign 0
- 04:26 gate smoke PASS (header and co-tenancy checked automatically); launching the series
- 04:26 cv start: launches 3p1d cv [2], 2p2d cv [3], coloc cv [3], 3p1d cv [3]
- 04:26 cv_3p1d_2 launch: next {2: (4.5, 1234)}
- 04:47 cv_3p1d_2 exit 0
- 04:47 cv_2p2d_3 launch: next {3: (2.5, 1234)}
- 05:32 cv_2p2d_3 exit 0
- 05:32 cv_coloc_3 launch: next {3: (5.2, 1234)}
- 05:32 2P2D CV 3 done: pass 2.3 (pooled 90.65%) / fail 2.5 (89.65%); 3P1D CV 2 done at 04:47: pass 4.8 / fail 5.2.
- 05:39 **graceful stop (user request):** paused the driver (stage.py cv, chain), let the running run
  coloc_cv3_r5.2_s2345 finish (97.9%, written 05:40), then ended that launch's torchrun before its next run wrote
  anything, and ended the paused driver. 0 of our processes left (team2 started its own GPU job at 05:39 afterwards).
  State: 3P1D CV 2 and 2P2D CV 3 complete; coloc CV 3 has r5.2 (both seeds, pooled 98.5%, pass) and continues upward
  on resume; 3P1D CV 3 not started.
- **To resume:** `stage.py cv` (finished runs are skipped; coloc CV 3 continues from its next rung, then 3P1D CV 3).
  The 2.5 h hard stop is stamped in raw/first_launch_epoch (04:25 UTC); for a later session, delete that file (or
  stamp a new time) so the remaining runs aren't refused.
- 09:35 **resume (user):** GPUs free. Kept the first session's stamp as raw/first_launch_epoch.session1 (04:25 UTC); a new 2.5 h clock starts at this launch. Remaining: coloc CV 3 (from r5.2 pass), then 3P1D CV 3.
- 09:35 cv start: launches 3p1d cv [2], 2p2d cv [3], coloc cv [3], 3p1d cv [3]
- 09:35 cv_3p1d_2: all ladders done
- 09:35 cv_2p2d_3: all ladders done
- 09:35 first GPU launch: no new rate starts after 12:05 UTC
- 09:35 cv_coloc_3 launch: next {3: (6.0, 1234)}
- 09:55 cv_coloc_3 exit 0
- 09:55 cv_3p1d_3 launch: next {3: (2.3, 1234)}
- 10:54 cv_3p1d_3 exit 0
- 10:54 cv end
- 10:54 run chain done
- 10:55 all 4 series done (3P1D CV 3 unbracketed above: ≥ 3.7); analyze.py, results.md, root report section. GPU time ≈ 1.25 h (04:25–05:40) + 1.32 h (09:35–10:54) = 2.57 h.
