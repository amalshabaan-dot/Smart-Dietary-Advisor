# `Expert System/engine/` — File Guide

One-paragraph purpose and status for every `.py` file directly under `engine/` (not subdirectories). Cross-references `PROJECT_STATUS_REPORT.md`'s file inventory rather than repeating it wholesale — this document is the up-to-date, engine-focused companion to it.

## Core pipeline & orchestration

**`filtering_engine.py`** — The Expert System engine. `DietaryExpertSystem.filter_recipes()` applies halal, allergy, and medical-condition filters (24 conditions, 40+ combination rules resolved via `rule_builder.py`) to the full recipe set, plus meal-type, GERD-specific, pet-recipe, and non-food-recipe exclusion. This is the absolute-safety layer every recommendation passes through before anything else runs. **KEEP — active, central, most heavily iterated file in the repo.**

**`rule_builder.py`** — Resolves a `UserProfile`'s life-stage, medical conditions, allergies, combined-condition rules, and dietary preferences into one merged rule set (numeric limits, blocked ingredients, warnings) that `filtering_engine.py` applies. **KEEP — active, called on every `filter_recipes()` invocation.**

**`scorer.py`** — Computes `_expert_score` (goal-weighted nutritional scoring used to rank the Expert System tab) and `explain_recipe()` (human-readable reason strings shown per recommendation). **KEEP — active.**

**`pipeline.py`** — `RecommendationPipeline`, the real integration point chaining Expert System → TOPSIS → personalization (NCF for known users / TasteProfile for cold-start). Exposes `recommend()` (single blended list), `recommend_three_tier()` (three independently-sized tabs — the one `api_interface.py` calls), and the stale `recommend_by_layer()` (see below). **KEEP — active, this is the real system.**

**`preference_learner.py`** — Lets a user's in-app ratings adjust TOPSIS criteria weights on the fly (e.g. "you rate high-protein recipes well → weight protein higher"), without touching NCF or retraining anything. Medical limits are never affected — only ranking. **KEEP — active, exercised by `test_all.py` and available to any caller passing `custom_criteria`.**

**`api_interface.py`** — The production entry point. `get_recommendations()` takes plain Python types (age/height/conditions/goal/etc.), builds a `UserProfile` internally, and returns a JSON-serializable three-tier dict — this is what Noor's Django backend calls, not any `main.py`. Loads recipe data + trained models once (module-level singleton), not per call. **KEEP — active, this is the real production surface.**

## NCF (collaborative filtering) cluster

**`ncf_model_v2.py`** — The NeuMF model definition itself (GMF + MLP branches, per He et al. 2017) plus `NCFRecommender` (train/predict/save/load wrapper). **KEEP — active, this is what `pipeline.py` loads at runtime.**

**`train_ncf.py`** — Trains NeuMF in explicit "predict the rating" mode. Produced `data/ncf_model_trained.pt`, the old model now confirmed weak (1.3% real interaction signal — `PROJECT_STATUS_REPORT.md` §4) and, as of this session's fix, **no longer the default `pipeline.py` loads.** **KEEP — historical/reference only, not used to produce the active model going forward.**

**`train_ncf_implicit.py`** — Trains NeuMF in implicit-feedback mode (He et al.'s original formulation), with proper HR@10/NDCG@10 leave-one-out evaluation. Produced `data/ncf_model_implicit_full.pt` — **the model `pipeline.py` now loads by default** (fixed this session; previously the default silently pointed at the old model despite this one being validated as meaningfully better in `PERSONALIZATION_PROOF.md`). **KEEP — active, this produced the current production model.**

**`diagnose_ncf.py`** — Loads a trained NCF checkpoint and answers one question with real numbers: did it learn genuine per-user interaction, or just popularity + rating-generosity bias? Outputs a Spearman rank-correlation check, a variance decomposition (popularity/generosity/interaction %), and embedding-diversity check. **KEEP — active diagnostic tool, should be re-run after any future retrain.**

**`test_ncf_model.py`** — Self-contained unit test for `NCFRecommender` using synthetic data with a known, engineered pattern (no real dataset needed) — verifies the model *can* learn per-user taste at all before ever touching real, noisy data. **KEEP — active unit test.**

## Presentation / demo / dev tooling

**`demo_users.py`** — Builds "demo user" cards (nutrition preferences inferred from real rating history) for presenting to a committee/audience — cosmetic, not part of the recommendation logic itself. **KEEP — active presentation tool.**

**`run_pipeline.py`** — CLI wrapper exercising `RecommendationPipeline` end-to-end: known-user vs. cold-start comparison, multi-user personalization proof. Doubles as an informal integration test for the pipeline. **KEEP — active dev/demo tool.**

**`profile_pipeline.py`** — Performance profiler: times each pipeline stage (Expert filter / TOPSIS / NCF / baseline) and sweeps `topsis_top_k`/`n_reference_users` to find bottlenecks. Not part of the runtime path. **KEEP — active dev tool, directly informed the Phase 2 performance fix.**

**`test_all.py`** — The project's regression suite: imports/versions check, model+encoder load, Expert System, TOPSIS with custom weights, `recommend()` (both scenarios), `recommend_by_layer()` (see below), `PreferenceLearner`, full personalization proof, and a performance budget check. **KEEP — active, 10/10 passing, run after every change in this project.**

## Stale / superseded (kept, clearly marked, not deleted)

**`pipeline.py`'s `recommend_by_layer()` method** (not a separate file, called out here since it's a distinct, documented decision) — predates the `TasteProfile` integration: its cold-start branch only does plain TOPSIS ranking, with no taste-based personalization at all, unlike `recommend()`/`recommend_three_tier()`. Now carries an explicit `STALE — do not use` comment in the source. **KEEP — `test_all.py`'s test #7 still exercises it as a regression check on the older 4-layer shape; deleting it would require also editing the test suite, which was judged more invasive than warranted for a quick cleanup pass (see Phase 3).**

---

## Why are there 7 separate files for "one model" (NCF)?

*(`ncf_model_v2.py`, `train_ncf.py`, `train_ncf_implicit.py`, `diagnose_ncf.py`, `test_ncf_model.py`, `pipeline.py`, `api_interface.py`)* — a direct answer for "why do you have so many files for one model?"

This isn't accidental sprawl — it's the standard separation of concerns in ML engineering, and each split exists for a concrete reason:

- **`ncf_model_v2.py` (architecture) is separate from any training script** because the model definition is a stable contract — the same `NCFModel`/`NCFRecommender` classes are loaded at inference time by `pipeline.py` in production, and reused by two different, independently-evolving training strategies (`train_ncf.py`, `train_ncf_implicit.py`). If the architecture lived inside a training script, `pipeline.py` would have to import a training file (with its argument parsing, file I/O, and CLI side effects) just to get a class definition — fragile and slow to import.

- **`train_ncf.py` and `train_ncf_implicit.py` are two files, not two branches in one script,** because they represent genuinely different training objectives (explicit rating regression vs. implicit feedback with negative sampling) with different data preparation, different loss functions, and different evaluation metrics (plain RMSE vs. HR@10/NDCG@10). Keeping them separate means either can be run, modified, or deleted without touching or risking the other — exactly what happened in practice: `train_ncf_implicit.py` superseded `train_ncf.py`'s output without a single line of `train_ncf.py` needing to change.

- **`diagnose_ncf.py` is separate from both training scripts** because diagnosis is something you run *after* training, often much later, against a checkpoint whose training script you may not even want to re-invoke (it doesn't need `reviews.csv` loaded, gradient computation, or an optimizer — just a saved model file). Bundling it into a training script would mean every diagnostic run drags in unrelated training machinery, and would make it impossible to diagnose a model whose original training script has since changed.

- **`test_ncf_model.py` is separate from everything else** because a unit test must be able to run in isolation, fast, without a 470MB `reviews.csv` on disk — it manufactures its own tiny synthetic dataset with a known ground-truth pattern specifically so it *doesn't* depend on training scripts, real data, or diagnostic tooling. A test that requires the full training pipeline to already have run isn't a unit test.

- **`pipeline.py` doesn't contain any NCF training or diagnostic code** because it has a single responsibility: orchestrate already-trained components (Expert System + TOPSIS + NCF + TasteProfile) at request time. It needs to load a checkpoint in milliseconds-to-seconds, not know how to produce one.

- **`api_interface.py` doesn't contain any pipeline orchestration logic** because it has a different single responsibility: translate between "plain Python types a Django view has on hand" and "whatever internal objects `pipeline.py` needs" — plus own the one-time-loading singleton. This is what lets the model, the pipeline, and the training code all evolve independently of the external contract Noor's backend depends on.

**The maintainability cost of merging these would be concrete, not hypothetical:** you couldn't re-run `diagnose_ncf.py` on an old checkpoint without dragging in whichever training script's dependencies happened to be bundled with it; you couldn't unit-test the model architecture without also exercising real-data loading and CLI argument parsing; a change to the implicit-feedback training loop would risk an accidental diff to the explicit-rating one sitting in the same file; and `api_interface.py`'s external contract (what Noor imports) would be coupled to internal training/diagnostic code that has nothing to do with serving a recommendation. Separate files with single responsibilities is what made it possible, in practice, to swap the entire active model (Phase 1 of this project) by changing two lines in `pipeline.py` and touching nothing else.
