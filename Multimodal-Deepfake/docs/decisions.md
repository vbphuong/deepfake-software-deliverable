# Architecture Decisions & Records

## Decisions

### ADR-0001: Project Scaffold Choices

- **Date:** 2024-01-01
- **Status:** Accepted
- **Context:** The COS40005 project requires a repository for multimodal deepfake detection research. Tooling must support both local development and cloud (Kaggle/Colab) execution.
- **Decision:**
  - Repo root folder: `xmodal-deepfake/`
  - Python package: `respsync`
  - Python version: 3.11 (highest version with stable `mediapipe` wheel support)
  - Config library: `pyyaml` (plain YAML loaded via `load_config`)
  - CLI: Removed; run scripts and modules directly
  - Lint/format: `ruff` (lint + format)
  - Tests: `pytest`
- **Consequences:** All team members use `ruff` for formatting and linting. Config is loaded via `respsync.config.load_config()`. Optional dependencies are imported lazily as real code is added.

## Rejected proposals

- **2024-01-01 — Large pre-built scaffold (PLAN_00):** rejected, too many empty modules and configs to track; grow the repo incrementally instead.
- **2024-01-01 — Complex configuration frameworks:** rejected, plain YAML via `pyyaml` is simpler and requires no specialized framework.
- **2024-01-01 — Pre-built CLI framework:** rejected, adds unnecessary abstraction before core algorithms exist.
- **2026-10-08 — Bonferroni per-test α = 0.005 for H0-S/H0-H:** rejected, same family-wise guarantee as Holm but never more powerful.
- **2026-10-08 — Keep H0-H decision-bearing with the breath-specificity gate:** rejected, gate not computable with a pause detector (no non-breath pauses); H0-H would always fail.
- **2026-10-08 — Pause duration as breath proxy in the gate:** rejected, long and short pauses differ in prosody as well as breath.
- **2026-10-08 — Detector quality gate (dev F1 ≥ 0.5, P ≥ 0.6):** rejected, dev numbers already known, threshold would be post hoc.
- **2026-10-07 — α = 0.01 per test for H0-S and H0-H:** rejected, family-wise error ≈ 2 %.
- **2026-10-15 — Fine-tuning a pretrained speech, AV-sync or deepfake backbone as M:** rejected, their inputs do not cover the shoulders, and gains could not be attributed to the respiratory method; pretrained AV models enter only as B1 and through fusion.
- **2026-10-15 — Event-gated segments as the main design:** rejected, detector recall ≈ 0.7 sets a ceiling on what the model sees; kept as an ablation.
- **2026-10-15 — A separate "shoulder-rise" event detector:** rejected, would add another hand-tuned threshold; the two-direction evidence is learned implicitly from dense segments.
- **2026-10-15 — A two-stage curriculum (event-cut first, then dense):** rejected, dense segments plus hint channels give the same effect in one stage.

## Pre-registered hypotheses

| ID | hypothesis | metric | decision rule | date fixed | commit |
|---|---|---|---|---|---|
| H0 | In real videos, audio inhalation onsets are followed by upward shoulder motion (speaker-level coupling) | T = mean over speakers of S(t) on r_shoulder; derangement permutation test (10,000), speaker level; window study L ∈ {4, 8, 15, 30} s | Accept iff p < 0.01; L_min = smallest L with AUC ≥ 0.60, 95% CI lower > 0.50, coverage1 ≥ 0.50; actions per PLAN_02b_v2 §6.5 | 2026-10-07 | TBD |
| H0 (amend-06) | In real videos, audio inhalation onsets are followed by upward shoulder motion (H0-S, Bonferroni-corrected) | T = mean over speakers of S(t) on r_shoulder; derangement permutation test (10,000), speaker level; window study L ∈ {4, 8, 15, 30} s | Accept iff p < 0.005 (Bonferroni k=2 over H0-S and H0-H); L_min = smallest L with AUC ≥ 0.60, 95% CI lower > 0.50, coverage1 ≥ 0.50; actions per PLAN_02b_v2 §6.5 | 2026-10-07 | TBD |
| H0-H | In real videos, audio inhalation onsets are followed by upward head motion (upper face ROI) beyond pause/prosodic head movement | T = mean over speakers of S(t) on r_head; derangement permutation test (10,000); breath-specificity gate (D = mean(B_i - P_i) > 0, sign-flip p < 0.05, n ≥ 30 speakers); window study L ∈ {4, 8, 15, 30} s | Accept iff p < 0.005, gate passed, L_min_H exists; actions per PLAN_02b Amendment 06 §4 | 2026-10-07 | TBD |
| H0 / H0-H (amend-07) | Same hypotheses as H0 (amend-06) and H0-H | r_shoulder = common mode (mean) of left and right lateral shoulder boxes, neck strip excluded; per-frame velocity = median vertical flow over top-25% gradient pixels; same estimator for r_head | Holm over {H0-S, H0-H}, family α = 0.01: smaller p < 0.005, then larger p < 0.01; replaces per-test 0.005; other criteria and actions unchanged | 2026-10-08 | TBD |
| H0 (amend-08) | In real videos, audio breath-pause onsets are followed by upward shoulder motion (speaker-level) | Events = pause onsets (detector §1, tuned on dev, frozen); T, derangement test (10,000), window study as v2 on r_shoulder (amendment 07 signal) | Accept iff p < 0.01 (H0-S only; H0-H report-only); L_min rule and actions per PLAN_02b_v2 §6.5; amendment 06 §4 table withdrawn | 2026-10-08 | TBD |
| G1 (PLAN_03 A4) | Respiration-motion cue survives standard encode spec (H.264 480p, CRF 23, 25 fps CFR, AAC 128 kb/s mono) | Window AUC at L ∈ {10, 30} s on 40 random H0-test speakers; shoulder motion; cross-speaker surrogate as in H0 | Pass iff AUC(10 s) >= 0.62 AND AUC(30 s) >= 0.70; else report and team lead decides (720p fallback) | 2026-10-10 | TBD |
| H1-M | A learned respiratory-consistency model M separates real from F1/F2 better than the frozen cue B0 | Window AUC, **val**, F1+F2 pooled vs real, L = 10 s | M is the main method iff AUC_val(M) ≥ AUC_val(B0) + 0.02 (point estimates, no CI requirement). Otherwise B0 stays main and M is reported as an ablation. M = the best PLAN_04 variant on val | 2026-10-15 | TBD |
| H1-Fus | Respiratory consistency is complementary to AV lip-sync | ΔAUC = AUC(fusion) − AUC(B1) on test, F1+F2 pooled, L = 10 s. Fusion = logistic regression on [main-method score, B1 score], fitted on val. Paired speaker-bootstrap 95 % CI | Claim complementarity iff the CI lower bound > 0 | 2026-10-15 | TBD |
| H1-F3 | Generalisation to an unseen generator (InfiniteTalk) | AUC of the main method, F3 vs real, test, L = 10 s and 15 s, speaker-bootstrap 95 % CI | Always reported. CI above 0.5 → "generalises"; CI includes 0.5 → scoped limitation, plus the coupling statistic T on F3 (H0 method) and fusion results | 2026-10-15 | TBD |
| H1 preprocessing amendment-01 | Primary shoulder boxes = pose-landmark static boxes detected on each clip (MediaPipe Pose landmarks 11/12, visibility ≥ 0.5, median per window, D = \|x11 − x12\|, static box width = 0.35·D, y from shoulder_y − 0.25·D to shoulder_y + 0.10·D, subtitle gap ≥ 20 px; evidence: caption bleed measured to ~12 px real / ~16 px fake above the labelled caption top); face-box-rule boxes become report-only replication | Non-fallback rate on real windows; coupling T on TRAIN with pose boxes vs old boxes (+20 px); visual audit of 30 windows | Acceptance (decided before any fake score): non-fallback ≥ 95 % of real windows; coupling T on TRAIN with pose boxes ≥ 0.9 × T with old boxes (+20 px); visual audit of 30 windows by Claude. If not met → old boxes + 20 px gap are primary and pose is report-only | 2026-10-18 | TBD |

Acceptance result 2026-10-19 (Claude verified from files): non-fallback 730/730 = 100 %; T_pose 0.544 vs T_old20 0.492 on train (ratio 1.10); visual audit 30/30 OK. → Pose boxes are primary.

**Fixed with H1:**
- **Split:** speaker split from `outputs/h1/windows.csv` at code commit `897a0b2`: 117 / 39 / 39 speakers, 540 / 190 / 191 W30 windows.
  - Test is used once, for the final numbers.
  - F3 exists only for test speakers and is never used for training, tuning or selection.
- **Windows:**
  - L = 30 s is the W30 window.
  - L = 10 s is the three non-overlapping thirds of each W30 window.
  - F3: L = 15 s is the W15 window; L = 10 s is its first 10 s.
- **Preprocessing:**
  - every clip, real or fake, is the spec-encoded mp4 (spec hash `b166fe81`);
  - shoulder boxes from `outputs/h1/shoulder_boxes_480.csv` (native→480p mapping (even width from the clip’s aspect, e.g. 776 for 1164×720) + 16 px macroblock guard below subtitles, `guard_px` 4); `encode_geom` for F3; (superseded by H1 preprocessing amendment-01, 2026-10-18)
  - shoulder boxes from `outputs/h1/shoulder_boxes_pose.csv` (primary, pose landmarks + 20 px subtitle gap); `outputs/h1/shoulder_boxes_480.csv` (report-only replication);
  - frozen pause-detector params `outputs/runs/h0_20261009/breath_params.json`;
  - frozen shoulder extractor (config `h0` values).
- **Primary measure:** window AUC per fake type on test, L = 10 s and 30 s (F3: 10 s and 15 s), 95 % CI by bootstrap over speakers (2000 resamples).
- **Methods:**
  - B0 — frozen H0 cue (mean pause-triggered shoulder response S per window);
  - A — feature-based learned baseline (Phase 4);
  - M — PLAN_04 model;
  - B1 — SyncNet-style AV-sync baseline;
  - Fusion.

**Report-only:**
- subtitle vs no-subtitle windows;
- pose-landmark shoulder boxes as a robustness replication; (superseded by H1 preprocessing amendment-01, 2026-10-18)
- face-box-rule shoulder boxes as a robustness replication;
- F3 coupling statistic T;
- sensitivity analysis without the pilot-seen test jobs 19, 434, 603, 475;
- ablations of §1 and the audio-only / shoulder-only controls.

- **2026-10-19 — dev rules before any F1/F2 score**:
  (a) Quality-only control (val, L=10): if AUC > 0.60 for F1 or F2, quality channels are excluded from M's attention branch in Phase 4.
  (b) Audio-only control is report-only. If its F2 AUC > 0.60, F2 results are flagged "audio-assisted". No change to any rule.
  (c) Controls are also reported without train jobs 247/249/250 (776-px source).
  (d) The d-zs variant score = mean of the 3 seed scores (ensemble), as pre-declared. Per-seed results are report-only.

## 2026-10-19 Phase 4 selection rule (before any Phase 4 number)

- **Candidates for M:** `d_zs_ens` (current M) and Phase-4 variants M, M0, M-mean, M-nohint, M-event, M+B0. Each variant is trained with seeds 42/43/44; its score is the mean of the 3 seeds' P(fake). Every variant initialises from the encoder `ssl_pose_sym_s42` (pre-declared), except M0 (random init).
- **Hyperparameters** are fixed as in PLAN_04 Phase 4. No tuning grid. Val is used only for early stopping and variant selection.
- **A Phase-4 variant replaces `d_zs_ens` as M iff:**
  - `AUC_val(variant, F1+F2 pooled, L=10) >= AUC_val(d_zs_ens, pooled, L=10) + 0.01`
  - AND `AUC_val(variant, F1, L=10) >= AUC_val(d_zs_ens, F1, L=10) - 0.01`.
  - If several variants qualify, pick the highest pooled AUC. Otherwise `d_zs_ens` stays M.
- **Baseline A** is report-only (not an M candidate).
- **Diagnostics (report-only):** (i) the selected variant scored on val S-within surrogates (`sig10_pose`, real vs S-within, L=10); (ii) variant M trained on F1 only (real vs F1).

## 2026-10-21 FREEZE for final test

2026-10-21 FREEZE for final test. Main method = d_zs_ens (H1-M passed on val). All methods, configs, checkpoints and the split are frozen at this commit. Test is evaluated once with scripts/run_final.py --final. Test numbers must not be used for any later selection or tuning; the extension track (PLAN_05) selects on val only and needs a fresh test set (J6) for its own held-out estimate. H1-Fus is evaluated later, when B1 exists, using the fusion fitted on val; nothing is re-selected.
F3 comparator: primary = all real test windows (first 15 s / first 10 s); paired-source comparison is report-only.

## 2026-10-21 note

2026-10-21 note: commit 889a337 changed the MIL val sanity check to log-only after the freeze. Claude verified: < 1 % of val rows differ (max 0.056), val AUCs identical to 4 decimals; no effect on any result.

## 2026-10-22 report-only experiment definitions (before any number)

- B1 = SyncNet (joonson/syncnet_python, syncnet_v2 + S3FD).
  - Per clip, take the longest face track and compute per-frame AV distances over offsets −15..+15.
  - For a time unit, mdist = mean over the unit's frames; conf = median(mdist) − min(mdist); score = −conf.
  - A unit with no track, or < 50 % of its frames tracked, gets conf = 0 (flagged and counted).
- H1-Fus is unchanged: LR on [d_zs_ens, B1] fitted on val (F1+F2 pooled, separately for L=10 and L=30), applied to test. The claim holds iff the paired speaker-bootstrap CI lower bound of AUC(fusion) − AUC(B1) on test (pooled, L=10) is > 0.
- AV offset: shift only the audio-view channels by ±1, ±2, ±3 steps (±100–300 ms) with edge padding. Threshold τ = the 95th percentile of val-real d_zs_ens scores at the same L.
- Window length: L ∈ {4, 6, 8, 10, 15, 20, 30} s, non-overlapping units from t = 0.
- CRF: re-encode the spec mp4 with video CRF 28 and 33 (same size/fps; audio stream copied). Shoulder boxes are reused. Same extractor.

## 2026-10-22 PLAN_06 test reporting

2026-10-22 PLAN_06 test reporting. The ablation variants A1–A6 (already trained, checkpoints fixed) and A0 are scored ONCE on test, report-only. The main method stays d_zs_ens whatever the result; nothing is adopted, re-trained or re-selected. The reading rules (±0.01, CI wording) stay on val; test columns are confirmatory. If test and val disagree, both are reported.


