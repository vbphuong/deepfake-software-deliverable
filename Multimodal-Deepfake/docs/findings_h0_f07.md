# F07 — H0 confirmatory result on the HDTF test set (2026-10-09)

Run: `outputs/runs/h0_20261009/`. Pre-registered rule: `docs/decisions.md` row **H0 (amend-08)**. Detector frozen from dev (`breath_params.json`: pause onset, k 6 dB, smooth 5, 0.2–1.5 s).

## Data
- 141 test speakers, 181 sub-segments, 422 min of video, 8,133 breath-pause events.
- 0 failed units. 3 clips excluded because scene cuts left no usable sub-segment: CathyMcMorrisRodgers1_1, JeffFlake_1, SherrodBrown1_0.
- Extraction cost: 223 CPU-minutes in total (flow_stride 2).

## Decision (H0-S, α = 0.01)
- **T_real = 0.410, p = 0.0001** (the smallest possible with 10,000 derangements). Effect size 24 SD of the null. All 141 speakers valid; 90 % of speakers have a positive mean response.
- Window study (AUC real vs mismatched-speaker surrogate, 95 % CI bootstrapped over speakers):

| L | coverage1 | AUC [95 % CI] | passes |
|---|---|---|---|
| 4 s | 0.35 | 0.58 [0.56, 0.60] | no (coverage, AUC) |
| **8 s** | 0.92 | **0.63 [0.61, 0.66]** | **yes** |
| 15 s | 1.00 | 0.68 [0.65, 0.71] | yes |
| 30 s | 1.00 | 0.73 [0.70, 0.77] | yes |

- **L_min = 8 s → "H0 accepted, 5 < L_min ≤ 30 s: need long-clip fake data (self-generated from HDTF or another long-clip set)."**

## Independent check (Claude, own code from part files and signals)
- Recomputed T_real: 0.4098 on shoulder, 0.3488 on head (identical to `results.json`).
- 200 derangements: null mean −0.001 ± 0.016, max +0.041, z ≈ 25.
- Event alignment verified: part `start_s` matches signal `meta_json` for all 181 units.

## Report-only
- **H0-H (r_head):** T = 0.349, p = 0.0001; window AUC 0.56 / 0.58 / 0.65 / 0.68 for L = 4 / 8 / 15 / 30. L_min_H = 15 s. No decision attached; the prosody confound is not separable.
- **Sensitivity:**
  - without the 25 speakers with mean |corr(sh, head)| > 0.5: T 0.400, p 0.0001;
  - without the top-5 % max_motion_roi speakers: T 0.429, p 0.0005;
  - per group (2,000 permutations each): RD 0.465, WDA 0.363, WRA 0.433, all p 0.0005.
- **Event-triggered average (shoulder):** a dip just before the pause start (≈ −0.3 s; shoulders lower while speaking), then a rise peaking at ≈ +0.7–0.8 s. This timing is consistent with an inhalation lifting the shoulders.
- **Response by pause duration:**

| pause duration | mean S |
|---|---|
| 0.15–0.3 s | 0.09 |
| 0.3–0.4 s | 0.12 |
| 0.4–0.6 s | 0.36 |
| 0.6–1.0 s | 0.74 |
| 1.0–2.0 s | 0.78 |

  This follows the dev finding that longer pauses almost always contain an inhalation.

## Caveats for the paper
- Events are breath-pause events. Dev precision against human labels: LOSO 0.59, recall 0.70.
- Part of the response may be non-respiratory posture change at phrase boundaries. Timing, direction and the duration gradient support respiration but do not prove it.
- The window AUC is real vs mismatched real audio. It is an upper-bound proxy for audio-replacement fakes, not a detection result on generated fakes; that is H1.

## Known diagnostic defects (report-only, do not affect the decision)
- `surr_eta` is all zeros: the surrogate event-triggered average was not computed, and the v2 bootstrap band is missing.
- `per_speaker.csv` column `mean_motion_energy` is constant 1.0, because it is the std of a z-scored signal.

## Addendum 2026-10-09 — blind spot-check of the detector on test speakers
- **Design:** 6 test speakers chosen at random with a fixed seed (2 per group, one window of ≤ 120 s each, 10.9 min in total), plus 2 extra clips with outlying detection rates.
  - Labels were made blind to the detector by the team, with the dev rules.
  - Scoring follows amendment 08 §2 (tolerance 0.25 s, `in?` counts as neither TP nor FP); events within 0.3 s of a window edge are ignored.
- **Random 6 (pooled):** F1 **0.70** [95 % CI over clips 0.63–0.78], P 0.73, R 0.68 (TP 135, FP 51, FN 65). Mean per-clip F1 0.69; range 0.58–0.83.
  - The dev LOSO estimate was F1 0.64, P 0.59. The detector generalises to unseen test speakers at least as well as the dev estimate suggested.
- **spot07** (Radio11, 6 events/min): the labeller found nothing abnormal. The detector missed 5 of 8 inhalations (R 0.38) but made no false positives.
- **spot08** (ShelleyMooreCapito1_1, 49 events/min): loud, steady background music masks the breaths. 0 `in`, 5 `in?` (seen, not heard); 13 of 15 detections are false positives.
  - Music makes the energy-based pause detector fire on non-pauses.
  - Only 3 of 181 test units have rates ≥ 39 /min (ShelleyMooreCapito1_0, ShelleyMooreCapito1_1, AustinScott2_0; ≈ 1.8 of 422 min), so the effect on H0 is negligible.
  - **For H1 / generation:** add an audio QC rule for background music, e.g. a detection-rate cap or a music/speech classifier, decided before generation.