# Learned M3 ranker (LightGBM LambdaRank)

Status: **built and tested, not promoted.** The congruence ranking is still what every student gets. The model files here were trained on **synthetic students and a simulated counsellor panel**, so they prove the pipeline works and say nothing about how well it would do with real students or real counsellors.

This is candidate (c) in `scoring.json` (`m3_recommender.candidates`) and `SCIENTIFIC_BASIS.md` §M3, implemented under ADR-0006's promotion rule.

## What was added

| Where (`backend/scoring/`) | What |
|---|---|
| `src/rahyaab_scoring/ranker.py` | Feature builder (shared by training and serving), the loader with its safety checks, scoring, and TreeSHAP explanations |
| `src/rahyaab_scoring/career_rank.py` | The best-matching careers behind a recommended path (a transparent rule, not learned) |
| `src/rahyaab_scoring/recommend.py` | Two optional arguments, `ranker=` and `careers=`. Without them, nothing changes |
| `tools/ml_synth.py` | Synthetic students and the simulated counsellor panel |
| `tools/train_ranker.py` | Training, cross-validation, evaluation, fairness check; writes `models/` |
| `tools/real_labels.py`, `tools/train_real.py` | Load the real counsellor panel's rankings (`panel_label` export) and train and cross-validate on them; write to `models_panel/` |
| `tools/sweep_ranker.py` | Hyperparameter search and multi-seed stability, split across machines with `--shard i/n` |
| `tools/ranker_registry_sql.py` | Prints the `model_version` INSERTs (inactive) for the manifest |
| `models/` | `ranker_{matric,inter,university}.txt`, `ranker_manifest.json`, `ranker_eval.json`, `RANKER_EVAL.md` |
| `tests/test_ranker.py`, `tests/test_career_rank.py` | 28 tests (the ML ones need `uv sync --extra ml`; CI installs it) |

## How it works

```
choices ──► M1 interests ─┐
puzzles ──► M2 abilities ─┼─► evidence gates (unchanged) ─► congruence fit for every path
marks ────────────────────┘                                   │
                                                              ├─► ranker.explain(): score + TreeSHAP per path
                                                              ▼
                              cards ordered by the ranker; reasons only where SHAP agrees
```

- **One row per (student, candidate path)**, 41 features (`ranker.FEATURE_NAMES`): the student's six interest scores, differentiation, coverage, repeated-pair agreement and mean SE; six ability scores (empty when not measured, which LightGBM handles natively) and which families the path needs; the path's O\*NET-derived RIASEC profile; and three congruence terms (interest shape, ability support, marks support), so the model learns corrections to the formula instead of rediscovering it.
- **Never features:** gender, district, school type, device (`scoring.json` `excluded_features`) and board. A test enforces it. Big Five is not used either, as before.
- **One model per class mode** (`matric` = class 8, `inter` = 9-10, `university` = 11-12), as in the `model_version` table. The `alevel` mode has no model and keeps congruence.
- **Monotone constraints:** more ability support, better marks or a closer interest shape never lowers a path's score, all else equal.
- **Explanations:** `Booster.predict(pred_contrib=True)` gives exact TreeSHAP values. They are summed per group (interest, ability, marks, context). A reason code (`interest_match`, `ability_support`, `marks_support`) is shown only if the existing rule for it holds **and** that group's SHAP sum is positive for that path. SHAP values are in the model's raw score units, not probabilities.
- **Careers:** for each recommended path, `extras["careers"]` lists up to 5 jobs from `careers.json` ranked by `0.6 × Phi(first type) + 0.4 × Phi(second type)`. `careers.json` holds only each job's two strongest types, so there is nothing to learn from.

### What stays on the congruence scale

With a ranker, the model decides the **order** of the three cards and the **reasons**. These stay as before: `fit`, `fit_band`, the contributions, doors, Plan B, the evidence and confidence rules, and the current-group check (FR-99). So a band is still a statement about congruence, and the three cards' `fit` values are **not necessarily descending**. Re-calibrating bands for the ranker's scores needs the real panel labels.

### Safety properties

- **Off by default.** The recommender uses a ranker only when one is passed in. `load_ranker()` returns `None` unless `lightgbm` is installed, the manifest and model file exist, the file's SHA-256 matches, the feature list matches, **and the model is marked `promoted: true`**.
- **Falls back, never fails.** A ranker for another mode or one that raises or returns a non-finite score gives the congruence result and `extras["ranker_fallback"]`.
- **Reproducible (RFC-0003).** Inference is single-threaded and deterministic. The model id goes into `model_versions` (so into `input_hash`) only when the ranker ordered the cards, so existing results keep their hash.
- **Cannot go live by accident.** The API saves a result only if every model version in it is active in `model_version` (FR-82), so the ranker also needs a registry row (below).

## Results on synthetic data

Test = 1,500 fresh synthetic students per mode, scored against an independent draw of the simulated panel's labels. The **ceiling** is the panel's own noiseless opinion scored against the same noisy labels: nothing can beat it on average. Full numbers: `models/RANKER_EVAL.md`.

| Mode | Paths per student | NDCG@3 model | NDCG@3 congruence | Ceiling | Gain (95% CI) |
|---|---|---|---|---|---|
| matric (8) | 4.65 | 0.966 | 0.878 | 0.979 | +0.089 (0.081 to 0.096) |
| inter (9-10) | 10 | 0.912 | 0.749 | 0.943 | +0.162 (0.151 to 0.174) |
| university (11-12) | 19 | 0.885 | 0.684 | 0.929 | +0.201 (0.189 to 0.213) |

Five-fold cross-validation grouped by student agrees (for example inter: 0.907 vs 0.742). The STEM-first-choice gap between two matched groups is within ±0.01 in all modes (limit 0.10).

**How to read this honestly:**
- The simulated counsellors were written to judge differently from the congruence formula (Holland-code agreement, penalties for a clearly weak required ability or low marks, per-rater noise). The model learned them well, about 82-88% of the way from congruence to the ceiling. That shows **the model can learn an expert's judgement from labels**. It does not show that real counsellors judge like this, or that congruence is 0.2 NDCG worse in real life.
- The model copies whatever panel it is trained on, quirks included. Example: for a student with I, R, C interests, strong numeracy and high marks, it ranks `a_level` just above `pre_engineering`, because the simulated panel's code-match rule rewards same-position letters. That is a property of the simulated labeller, not evidence about students.
- The fairness check uses a random group label, independent of every trait, so a gap near 0 tests the pipeline, not the model's behaviour on real groups.
- In `matric` there are only 4 to 5 candidate paths for most boards, so "top 3 of 4" is easy for any ranker.
- The promotion rule (NDCG@3 up by at least 0.05, 95% CI above 0, fairness gap at most 0.10) is met on synthetic data in all three modes. The model is still `promoted: false`, with the reason in its manifest entry.

## Running it

```bash
cd backend/scoring
uv sync --extra ml
uv run python tools/train_ranker.py                 # all modes; add --modes inter --train 1500 for a quick run
uv run pytest -q                                    # includes the ML tests
```

Training is deterministic for a given seed and LightGBM version (single thread, `deterministic=True`).

## Using your PCs (optional, no Claude needed)

Training is light, so the only real use for several machines is repeating it many times. `tools/sweep_ranker.py` tries random LightGBM settings, each scored by cross-validation under several seeds, and is built to split across machines. On PC `i` of 5 (`i` = 0 to 4):

```bash
uv run python tools/sweep_ranker.py --mode inter --trials 200 --seeds 5 --shard i/5 --out sweep
# copy the five sweep/shard_*.jsonl files into one folder, then
uv run python tools/sweep_ranker.py --summarize sweep
```

Re-running a shard resumes where it stopped. Add `--labels export.json` to search on the real vignettes (the run that matters once labels exist). The seeds show whether a setting is stable or just lucky; with only 30 to 60 vignettes per mode, expect wide spread. On synthetic data a sweep only tunes the simulation, so wait for real labels.

## Turning it on (when real labels exist)

1. **Get real labels.** The counsellor panel ranks the vignettes (`panel_label` table, `POST /research/labels`, V5). Export the table as JSON or CSV (`vignette_id`, `rater_id`, `ranked_streams`) and run `uv run python tools/train_real.py --labels export.json`. `real_labels.py` turns each vignette into the same features the live scorer produces and the panel's rankings into Borda labels (3 / 2 / 1). It cannot see marks (vignettes have none), so add marks to the research vignette set if the panel's judgement depends on them. The shipped `vignettes.json` is marked synthetic; use the research set.
2. **Read the evaluation** `train_real.py` prints and saves (`models_panel/ranker_eval_panel.json`): repeated cross-validation where every vignette is scored by models that never saw it, against congruence on the same vignettes, with a bootstrap interval. Check the panel's own rater agreement first: if the raters barely agree with each other, no ranker can match them. Report the NDCG@3 gain with its interval and the V6 fairness check on real group labels. With N of 100 to 150 this is exploratory, as `SCIENTIFIC_BASIS.md` already says.
3. **Promote only if the rule holds**, by setting `promoted: true` in the manifest entry (and recording the evidence in `eval_report_uri`).
4. **Register it:** `uv run python tools/ranker_registry_sql.py --artifact-base <where the files are stored>/`, run the INSERTs, review, then `UPDATE model_version SET active = true WHERE id = '...'`. Only one version per kind and mode can be active (`one_active_model`).
5. **Wire the API.** In `backend/api/src/rahyaab_api/routers/results.py`, load the ranker once at start-up and pass it in. The mode is derived from the grade (8 is `matric`, 9-10 `inter`, 11-12 `university`):

   ```python
   from rahyaab_scoring import ranker

   rk = ranker.load_ranker(mode)          # None unless installed, valid and promoted
   result = recommend.recommend(choices, context, streams, scoring, theta_ability, ranker=rk, careers=careers_json)
   ```

   The API image must be built with `uv sync --extra ml` and `RAHYAAB_RANKER_DIR` pointed at the model files (the default path is relative to the source tree, which does not hold once the package is installed). Add `careers.json` to the image's `design/game/frameworks` copy if you pass `careers=`.

## Known limits

- **The phone's offline result is unchanged.** `frontend/mobile/src/results/scorer.ts` is a TypeScript copy of the congruence scorer, with a parity test against `golden.json`. A learned ranker would only apply to the server's result, so the two could disagree. Decide whether the app should show only server results, or export the model to the phone, before turning it on.
- **Bands and card order can disagree** (see above).
- **Not wired into the API on purpose.** It needs real labels first, and the registry check makes the step explicit.
- **Careers are rule-based**, and the careers list is the O\*NET set the paths lead to, not Pakistani course or university data. Recommending courses or institutions needs a catalogue and outcome data the project does not have yet.
