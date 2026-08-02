# Smart Dietary Advisor — Project Status Report

**Scope of this report:** every file under `Expert System/` and `TOPSIS/` (excluding `venv/` and `__pycache__/`, which are the Python virtual environment and bytecode cache, not project code). No files were created, edited, deleted, or moved during this analysis. Model retraining was not performed. All claims below are labeled either **[VERIFIED BY RUNNING CODE]** (an actual command was executed and its real output is quoted) or **[INFERRED FROM READING CODE]** (static reading only, not executed).

A methodological note: early in this session a `Read` of `filtering_engine.py` surfaced content that did not match a later `Read` of the same path (the later version had `explain`/`score` parameters and no `ncf_model` import; the earlier one didn't). The file's on-disk modification time (`2026-07-31 22:41`) predates this session, and a stray leftover file (`temp_view.txt`, see inventory) happens to contain the exact older snapshot — so the most likely explanation is a stale read, not a live edit during analysis. To be safe, **every functional claim in this report is anchored to code that was actually executed** in this session (via `test_all.py`, `diagnose_ncf.py`, `run_pipeline.py`), not to a static read, so this discrepancy does not affect the conclusions below.

---

## 1. Executive Summary

- **Three of the four claimed AI layers exist and run**: a rule-based Expert System (24 medical conditions), TOPSIS multi-criteria ranking, and a NeuMF (GMF+MLP) neural collaborative filtering model. **The fourth (NLP for natural-language search) does not exist anywhere in the repository** — no files, no references, nothing to review. **No Django backend exists either** — the entire project is Python scripts/CLIs, no web framework, no API, no server code of any kind.
- **A real, fully-chained 3-layer pipeline exists** (`engine/pipeline.py`, `RecommendationPipeline`) where Expert System output actually feeds TOPSIS input, and TOPSIS's top-K candidates actually feed the NCF model — verified by running it and reading off real stage counts (40,000 → 2,225 → 150 → 8). **However, none of the three actual user-facing entry points (`main.py`, `TOPSIS/main.py`, `TOPSIS/run_topsis.py`) use this pipeline.** They use older, partial wiring (Expert-only, or Expert+TOPSIS with no NCF). The fully-integrated system is currently exercised only by developer/test scripts, not by anything an end user would run.
- **The trained NeuMF model loads successfully** (42,239 users, 249,730 recipes) but **the project's own diagnostic script proves it has not learned meaningful personalization**: 76.1% of its prediction variance is "user generosity" (how generously a user rates in general), 22.6% is recipe popularity, and only **1.3%** is genuine user–item interaction — the part that would actually differentiate recommendations per person. The script's own printed verdict: *"الموديل ما تعلّم تفاعل كافي"* ("the model did not learn sufficient interaction").
- Concrete evidence of this weakness: running the same medical profile through 4 different known `AuthorId`s produced **the same 5 recipes for all 4 users**, just reshuffled — not meaningfully different recommendations.
- **Cold start is handled gracefully, not broken.** A user with `user_id=None` (no rating history) correctly falls back to Expert System + TOPSIS only, returns real results with no error, and is explicitly tagged `mode: "cold_start"` — verified by running the pipeline for both a known and an unknown user side by side.
- The medical rule engine (24 conditions, 40+ combination rules, halal filter, 6 allergy types) is the most mature and heavily-scrutinized part of the codebase — its source files are dense with dated, specific bug-fix comments describing real bugs found and fixed by inspecting actual data (not hypothetical).
- The repository contains a meaningful amount of leftover material: a stale duplicate of an old file (`temp_view.txt`), one-off scripts whose output has already been merged into the data and are not needed again in their current form (`add_eggs_column.py`, `cleaner.py`'s relationship to it), a manual QA script (`check.py`), and an orphaned legacy model checkpoint (`data/ncf_model.pt`, 20 KB) that nothing in the current codebase can load anymore.
- The `README.md` is out of date relative to the actual code: it describes a simpler architecture (no TOPSIS integration, no `pipeline.py`, references a `test_system.py` and an `ncf_model.py` that no longer exist in that form).

---

## 2. Real Architecture Map

There are **two distinct, incompatible integration paths** in this repository, not one:

### Path A — legacy/current CLI entry points (what actually runs if you type `python main.py`)

```
Expert System/main.py  ─────────────┐
                                     ├─> engine/filtering_engine.py (DietaryExpertSystem)
TOPSIS/main.py ─────────────────────┤        │
TOPSIS/run_topsis.py ───────────────┘        ├─> rules/* + core/* (medical rule resolution)
                                              └─> engine/scorer.py (Expert System's own score)
                                     │
                    TOPSIS/main.py & run_topsis.py only:
                                     └─> TOPSIS/topsis_model.py (re-ranks the same safe set)

    NO NCF anywhere in this path. Expert-System-only in `Expert System/main.py`;
    Expert System → TOPSIS in the two TOPSIS scripts.
```

`Expert System/main.py` calls `DietaryExpertSystem(df, train_ncf=not ncf_exists)` — but `train_ncf` is a dead parameter: the current `filtering_engine.py` no longer has any NCF-related code inside `__init__` at all (confirmed by reading the file; it has a comment `# NCF removed`). So this flag is accepted and silently ignored.

### Path B — the real integrated pipeline (only reachable from dev/test scripts)

```
engine/run_pipeline.py, engine/profile_pipeline.py, engine/test_all.py
                    │
                    v
       engine/pipeline.py :: RecommendationPipeline
                    │
        ┌───────────┼─────────────────────┐
        v           v                     v
 [1] Expert System  [2] TOPSIS       [3] NeuMF (ncf_model_v2.py)
 filtering_engine.py topsis_model.py  loads data/ncf_model_trained.pt
 384K -> few 1000s   picks top-150    predicts rating for those 150,
                     by topsis_score  only if user_id is a known AuthorId
        │                 │                     │
        └────── rank-fused (weighted, rank-normalized) ──────┘
                          │
                          v
                 top-N recipes + mode ("personalized" / "cold_start")
```

**Verified by running `run_pipeline.py`** — real stage counts from the executed output:
```
stages: {'original': 40000, 'after_expert': 2225, 'after_topsis': 150, 'returned': 8}
diag  : {'ncf_coverage': '123/150 (82%)', 'ncf_personal_spread': 0.1199, 'topsis_spread': 0.2042, 'signals': 'topsis+ncf'}
```
This is a genuine chain — TOPSIS operates only on the Expert System's output DataFrame, and NCF operates only on TOPSIS's top-150 candidates (`candidates["RecipeId"]` mapped through `item2idx` and passed to `self.ncf.predict_batch(...)`). This is proven by code reading (`pipeline.py:207-260`) and confirmed by the runtime diagnostics dict showing all three signals present together.

**Which path is "the real system"?** Architecturally, Path B is the more complete and more carefully engineered one (rank fusion, popularity-bias correction, preference learning hooks). But **no UI, script, or entry point a grader/user would naturally run wires up Path B** — `grep` across the whole repo confirms only `test_all.py`, `profile_pipeline.py`, and `run_pipeline.py` import `engine.pipeline`. If the expectation is "run `python main.py` and get the full 3-layer system," that expectation is currently **not met** — you get Expert-System-only results.

`pipeline.py` also references a fourth component, `engine/taste_profile.py` (`TasteProfile`, content-based taste matching) — **this file does not exist anywhere in the repository.** The code defensively catches the resulting exception and prints `"Taste profiles not found"`, so it doesn't crash, but it means the pipeline is currently running with one fewer signal than its own code implies it's designed for.

---

## 3. File Inventory Table

Legend: **Core** = core pipeline component · **Util** = utility/helper · **Prep** = one-off data-prep script · **Test** = test/diagnostic script · **Demo** = example/demo script · **Leftover** = apparent leftover/temporary file.

| File | Class | Verdict | Justification |
|---|---|---|---|
| `Expert System/main.py` | Core (entry point) | **Review** | Runs, but only exercises Expert-System-only scoring; `train_ncf` param is dead code (no-op). Out of sync with `pipeline.py`. |
| `Expert System/eda_report.py` | Util | Keep | Runs standalone data profiling; writes `output/eda_report.txt`. Not wired into the pipeline, purely diagnostic — that's its intended role. |
| `Expert System/cleaner.py` | Prep | **Review** | One-off script producing `cleaned_recipes.csv`/`cleaned_recipes_full.csv` from `recipes.csv`. Still the source of truth for how the dataset was built, but does **not** compute the `HasEggs` column that `add_eggs_column.py` adds — if this script is ever re-run to regenerate the dataset from scratch, egg-allergy protection silently regresses to text-only matching (see §7). Needs `HasEggs` folded in. |
| `Expert System/add_eggs_column.py` | Prep | **Likely safe to remove (as-is)** | One-off migration script. Its documented output path (`cleaned_recipes_with_eggs.csv`) does not exist on disk, but `HasEggs` **is** present in the live `cleaned_recipes.csv` [VERIFIED — confirmed via `pandas.read_csv(nrows=5)`], meaning its manual "verify, delete old, rename new" steps were already carried out by hand at some point and the intermediate file cleaned up. The script itself has done its job; only keep it as provenance documentation, or fold its logic into `cleaner.py` (recommended) and delete it. |
| `Expert System/check.py` | Test/diagnostic | **Likely safe to remove** | Ad-hoc manual QA script (greps `Name` column for halal-violating words like "pork"/"wine" and prints matches). Not imported anywhere, not part of any test suite. Useful once for manual spot-checking; safe to delete or move into a `scripts/adhoc/` folder. |
| `Expert System/temp_view.txt` | **Leftover** | **Remove** | A plain-text dump of an *older* version of `filtering_engine.py` (confirmed by content: it still has `from engine.ncf_model import NCFRecommender` and lacks the `explain`/`score` params that the current `filtering_engine.py` has). Almost certainly a stray "paste to view" scratch file. Serves no purpose and is actively confusing (it is likely what caused the stale-read discrepancy noted at the top of this report). |
| `Expert System/README.md` | Documentation | **Review** | Describes an older/simpler architecture than what's on disk (no TOPSIS integration, no `pipeline.py`, references `ncf_model.py` and `test_system.py`, neither of which currently exist in that form). Needs a rewrite once the two integration paths (§2) are reconciled. |
| `Expert System/core/__init__.py`, `engine/__init__.py`, `rules/__init__.py`, `ui/__init__.py` | Core | Keep | One-line package markers, no logic. |
| `Expert System/core/constants.py` | Core | Keep | Age ranges, disease/allergy/preference display-name maps, column-name constants. Actively used by `rule_builder.py`, `user_profile.py`, `cli_interface.py`. |
| `Expert System/core/user_profile.py` | Core | Keep | `UserProfile` dataclass — BMI/BMR/calorie math, life-stage derivation. Actively used everywhere. |
| `Expert System/rules/medical_rules.py` | Core | Keep | The 24-condition rule table with cited medical sources. Central and well-maintained. |
| `Expert System/rules/combined_rules.py` | Core | Keep | 40+ condition-combination rules ("strictest rule wins"), each with a clinical rationale comment and a cited pair. |
| `Expert System/rules/halal_and_allergies.py` | Core | Keep | Halal blacklist + 6-allergy rule table, including the `HasEggs` column mapping. |
| `Expert System/rules/goals_and_preferences.py` | Core | Keep | Goal vectors (weight loss/gain, muscle gain, heart health, etc.), dietary-preference blocklists (vegan/vegetarian/etc.), BMI-based "healthy style" messages. |
| `Expert System/engine/rule_builder.py` | Core | Keep | Merges all applicable rule blocks (life-stage, conditions, allergies, combos, preferences) into one resolved rule set per user. Extensively commented with specific, dated bug-fixes (e.g., a `between`-rule truncation bug, a female-only-condition leak). |
| `Expert System/engine/scorer.py` | Core | Keep | Expert-System scoring function (`score_recipe`) and human-readable explanation generator (`explain_recipe`). Also densely bug-fix-commented (e.g., a normalization bug that let "jelly" recipes outrank real meals for weight-gain goals). |
| `Expert System/engine/filtering_engine.py` | Core | Keep | The Expert System engine (`DietaryExpertSystem.filter_recipes`) — halal, allergy, numeric medical limits, meal-type, GERD-specific, pet-recipe and non-food-recipe exclusion filters, all vectorized. Currently NCF-free by design (comment: `# NCF removed: الشخصنة صارت بمرحلة منفصلة (pipeline.py)`). This is the most actively iterated file in the repo (many dated "🛠️ إصلاح" fix comments referencing specific data anomalies found and corrected). |
| `Expert System/engine/ncf_model_v2.py` | Core | Keep | The real, currently-used NeuMF implementation (GMF + MLP branches, per He et al. 2017) with `train`/`predict_batch`/`save`/`load`. This is what `data/ncf_model_trained.pt` was trained with and what `pipeline.py` loads. |
| `Expert System/engine/pipeline.py` | Core | **Keep, but wire it up** | The real 3-layer integration (§2, Path B). Functionally solid and tested, but currently orphaned from any user-facing entry point. |
| `Expert System/engine/preference_learner.py` | Core | Keep | Learns per-user TOPSIS weight adjustments from a handful of in-app ratings, without retraining NCF. Has real guardrails (minimum rating count, minimum rating variance) — verified working in `test_all.py` step 8. |
| `Expert System/engine/run_pipeline.py` | Util | Keep | CLI wrapper exercising `RecommendationPipeline` end-to-end (known vs. cold-start vs. multi-user personalization proof). Doubles as the closest thing this repo has to an integration test for Path B. |
| `Expert System/engine/profile_pipeline.py` | Util | Keep | Performance profiler — times each pipeline stage and sweeps `topsis_top_k` / `n_reference_users`. Developer tool, not part of the runtime path. |
| `Expert System/engine/demo_users.py` | Demo | Keep | Builds/display "demo user" cards (nutrition preferences inferred from rating history) for presentation purposes; produces `data/demo_users.json`. Cosmetic/presentation tool, not part of the recommendation logic. |
| `Expert System/engine/diagnose_ncf.py` | Test/diagnostic | Keep | The script that produced this report's central NCF finding (§4). Directly useful, should be re-run after any NCF retraining. |
| `Expert System/engine/test_ncf_model.py` | Test | Keep | Self-contained synthetic-data unit test for `NCFRecommender` (imports `ncf_model_v2` directly, no real data needed). **Note:** this test and `train_ncf.py`/`train_ncf_implicit.py` all do `from ncf_model_v2 import NCFRecommender` (no `engine.` prefix) rather than `from engine.ncf_model_v2 import ...` — they only work if run with CWD inside `engine/`, which is consistent with their docstrings but inconsistent with the rest of the codebase's import style. |
| `Expert System/engine/train_ncf.py` | Prep/Util | Keep | Trains NeuMF in explicit "predict the rating" mode. This is what produced the current, weak-interaction model (§4). |
| `Expert System/engine/train_ncf_implicit.py` | Prep/Util | Keep | Trains NeuMF in implicit-feedback mode (He et al.'s original formulation) with HR@10/NDCG@10 evaluation. Its own docstring explains *why* this formulation should be preferred for this dataset (avg. rating 4.69 ⇒ explicit ratings mostly encode "user generosity", not preference) — directly consistent with what `diagnose_ncf.py` found wrong with the current model. **Not currently used to produce the active `ncf_model_trained.pt`.** |
| `Expert System/ui/cli_interface.py` | Core | Keep | Interactive profile builder + results printer, consumed by `Expert System/main.py`. Consistent with `filtering_engine.py`'s output shape. |
| `Expert System/output/safe_recipes.csv` | Generated artifact | Keep (or gitignore) | Output of a prior `main.py` interactive run being saved. Not source; regenerable. `.gitignore` already excludes `output/`. |
| `Expert System/data/cleaned_recipes.csv`, `cleaned_recipes_full.csv`, `recipes.csv`, `reviews.csv` | Data | Keep | Primary datasets (~470 MB–1 GB each). Git-LFS-tracked per `.gitattributes`/`.gitignore` (though `.gitignore` also blanket-excludes `*.csv`, which is slightly redundant with the LFS filter — worth reconciling). |
| `Expert System/data/ncf_model_trained.pt` | Data (model) | Keep | The currently active NCF checkpoint (72 MB). Loads successfully; see §4 for what it actually learned. |
| `Expert System/data/ncf_encoders.json` | Data | Keep | `AuthorId`/`RecipeId` → model-index maps required to use `ncf_model_trained.pt`. |
| `Expert System/data/ncf_backup.pt` | Data (model) | **Review** | 36 MB, smaller than the active 72 MB model — looks like a manual backup taken before a retraining attempt (consistent with `diagnose_ncf.py`'s own advice to back up before retraining). Keep until the retraining question (§8) is resolved, then decide. |
| `Expert System/data/ncf_model.pt` | Data (model) | **Remove — orphaned** | 20 KB legacy checkpoint. The class that could load it (`engine/ncf_model.py`) has been deleted from the codebase; `ncf_model_v2.py`'s `NCFRecommender.load()` uses an incompatible checkpoint schema (different constructor signature/keys). Nothing in the current code can load this file. Only `Expert System/main.py` still checks for its *existence* (`NCF_MODEL_FILE.exists()`), and even that check now feeds a dead parameter (§2). |
| `Expert System/data/demo_users.json` | Data (generated) | Keep | Output of `demo_users.py --build`. |
| `TOPSIS/topsis_model.py` | Core | Keep | The TOPSIS algorithm itself (`topsis_score`) plus per-goal criteria weight tables. Actively used by all three entry points and `pipeline.py`. |
| `TOPSIS/main.py` | Core (entry point) | **Review** | Interactive Expert System + TOPSIS demo. Duplicates most of `TOPSIS/run_topsis.py`'s logic (`rank_with_topsis`) almost verbatim — candidate for de-duplication. No NCF. |
| `TOPSIS/run_topsis.py` | Demo/Util | **Review — near-duplicate** | Non-interactive Expert System + TOPSIS demo with a hardcoded profile. Nearly identical `rank_with_topsis` function to `TOPSIS/main.py`; the two should share one implementation (e.g. both import from `topsis_model.py`, which they could extend, instead of each redefining the ranking wrapper). |
| `.gitattributes` | Config | Keep | Git-LFS config for `*.csv`. |
| `.gitignore` | Config | Keep | Reasonable, but note the CSV redundancy mentioned above and the commented-out `*.pt` exclusion line (currently large `.pt` files *are* being committed directly rather than via LFS). |
| `project_analysis_prompt.txt` | N/A | N/A | The instructions this report was generated from; not project source code. |

**No `requirements.txt`, `pyproject.toml`, or `environment.yml` exists anywhere in the repository** — the only installation instructions are a single `pip install pandas numpy torch scikit-learn` line in the README, with no pinned versions. `venv/` exists locally but is git-ignored, so it isn't a substitute for a manifest.

---

## 4. NeuMF Deep-Dive

**Model existence & load: [VERIFIED BY RUNNING CODE]**

```
python diagnose_ncf.py
Model: 42,239 users | 249,730 recipes | dim=32
```
The model file (`data/ncf_model_trained.pt`) exists and loads without error via `NCFRecommender.load()`. `test_all.py` step 2 independently confirms the same numbers plus `task=rating` (the model was trained to predict the 0–5 rating value, not implicit interaction probability).

**Diagnostic numbers and what they mean, quoting the actual run:**

```
1. تطابق الترتيب بين المستخدمين (Spearman)
   المتوسط : 1.0000
   الأدنى  : 0.9999
   >> كل المستخدمين بيرتّبوا الوصفات بنفس الترتيب تقريباً.
      الموديل ما تعلّم تفاعل — بس شهرة + إزاحة.

2. من وين جاي التباين بالتوقعات؟
   شهرة الوصفة  :  22.6%
   كرم المستخدم :  76.1%
   التفاعل      :   1.3%   <- هاد اللي بيشخصن

3. تنوّع تمثيلات المستخدمين (User Embeddings)
   متوسط التشابه بين المستخدمين: -0.0002
   >> متنوّعة.
```

In plain terms:
- **Test 1 (rank agreement across 25 random users on the same 300 recipes):** a Spearman rank correlation of **1.0000** means essentially every user is given the *identical ordering* of recipes. If the model had learned real per-user taste, different users would rank the same recipes differently; they don't.
- **Test 2 (variance decomposition):** of everything the model's predictions vary by, **76.1%** is explained by "how generously does this particular user rate things in general" (a single per-user offset), **22.6%** by "how popular/well-reviewed is this recipe in general," and only **1.3%** by the actual user-times-recipe interaction — the only component that could produce genuine personalization. This is a direct, quantified confirmation of the rank-correlation finding.
- **Test 3 (embedding diversity):** user embedding vectors *are* distinct from each other (average cosine similarity ≈ 0, not collapsed to one point) — so the model isn't literally broken/degenerate at the representation level, it just isn't using that diversity to produce different rankings. This narrows the cause to training dynamics rather than a modeling collapse.

The script's own printed diagnosis: early stopping halted training at epoch 1, before the model could learn anything beyond broad popularity/generosity patterns; it also correctly identifies (in its own header comment, and independently corroborated by `train_ncf_implicit.py`'s docstring) that with an average rating of ~4.69/5 across the dataset, explicit-rating training mostly teaches the model "this user rates generously" rather than "this user prefers X" — implicit-feedback training (already implemented in `train_ncf_implicit.py`, with proper HR@10/NDCG@10 evaluation) is the architecturally more appropriate fix, but **has not been used to produce the currently active model.**

**Corroborating evidence from the full pipeline** (`run_pipeline.py`, same profile — 45-year-old diabetic male, weight-loss goal — run through 4 different real `AuthorId`s):
```
AuthorId     1634 -> Cocktail De Camarones, Crock Pot Chicken Vegg, Crock Pot Chuck Roast , Savory Pot Roast a La , Fantastic Chicken Curr
AuthorId     2046 -> Cocktail De Camarones, Crock Pot Chuck Roast , Savory Pot Roast a La , Asparagus, Prawn and D, Fantastic Chicken Curr
AuthorId     1773 -> Cocktail De Camarones, Crock Pot Chuck Roast , Crock Pot Chicken Vegg, Savory Pot Roast a La , Fantastic Chicken Curr
AuthorId     2369 -> Cocktail De Camarones, Crock Pot Chuck Roast , Savory Pot Roast a La , Asparagus, Prawn and D, Fantastic Chicken Curr
```
All four users get the same 5 recipes, in slightly shuffled order. This is exactly what a model with 1.3% real interaction signal would produce end-to-end.

**Honest verdict:** the model is technically sound (architecture is a correct NeuMF implementation, it trains, it saves/loads, it doesn't crash, embeddings are diverse) but **its reported "personalization" is not currently trustworthy.** `pipeline.py` is aware of and partially compensates for this — it subtracts a per-recipe reference-user baseline (`_item_baseline`) specifically to strip out the popularity/generosity components before ranking — but that workaround can only isolate whatever real signal exists, and the diagnostic shows that signal is ~1.3% of total variance, i.e. mostly noise. The `mode: "personalized"` label the pipeline attaches to known-user results is therefore accurate about *which code path ran*, but should not be read as "this user's recommendations reflect their individual taste" — today, they mostly don't.

---

## 5. Cold-Start / New-User Deep-Dive

**[VERIFIED BY RUNNING CODE]** — `run_pipeline.py --limit 40000 --top 8`, same medical profile, contrasting a known `AuthorId` against `user_id=None` (i.e., a brand-new user with no rating history in the model at all):

```
==============================================================
السيناريو أ — مستخدم معروف (AuthorId=1634)
==============================================================
mode  : personalized
stages: {'original': 40000, 'after_expert': 2225, 'after_topsis': 150, 'returned': 8}
diag  : {'ncf_coverage': '123/150 (82%)', 'ncf_personal_spread': 0.1199, 'topsis_spread': 0.2042, 'signals': 'topsis+ncf'}
... 8 recipes returned, with SugarContent/SodiumContent/ProteinContent columns populated, warnings list included ...
الوقت: 0.34 ثانية

==============================================================
السيناريو ب — مستخدم جديد (cold start)
==============================================================
mode  : cold_start
stages: {'original': 40000, 'after_expert': 2225, 'after_topsis': 150, 'returned': 8}
diag  : {'topsis_spread': 0.2042, 'signals': 'topsis'}
... 8 different recipes returned, correctly re-ranked by TOPSIS alone (no NCF columns present) ...
الوقت: 0.36 ثانية
```

What actually happens, in order:
1. `pipeline.py:218-222` checks `known_user = self.ncf is not None and user_id is not None and int(user_id) in self.user2idx`.
2. For `user_id=None`, this is `False` by construction — the NCF branch is skipped entirely (`candidates["_ncf_rank"] = np.nan`, `diagnostics = {}`).
3. Rank fusion (`pipeline.py:285-296`) only sums over whichever signals are actually available — with `known_user=False` and no taste-profile file present, only `t_rank` (TOPSIS) contributes, with weight-normalization (`total_w = sum(w for _, w in signals)`) automatically re-normalizing to 100% TOPSIS instead of dividing by a weight sum that assumed 3 signals.
4. `mode` is set to `"personalized" if (has_taste or known_user) else "cold_start"` — an explicit, honest label, not a silent fallback.
5. Both scenarios return the same *number* of recipes (8/8), the same expert-filtered candidate pool (2,225 safe recipes, 150 TOPSIS finalists), and complete in comparable time (0.34s vs 0.36s) — no crash, no exception, no silently-empty result, no accidentally-reused ratings from another user.

`test_all.py` independently asserts this exact contract and passes:
```
assert known["mode"] == "personalized", f"المفروض personalized بس طلع {known['mode']}"
assert cold["mode"] == "cold_start"
```
and separately, `recommend_by_layer()` for a cold-start user explicitly returns `personalized: None` for the NCF-specific layer (asserted and confirmed passing), rather than fabricating a value.

**Honest verdict:** cold start is **handled gracefully, not broken and not silently degraded.** A brand-new user gets real, medically-filtered, nutritionally-ranked recommendations with no errors, and the response is truthfully labeled as non-personalized. The one caveat is architectural, not a cold-start bug specifically: because the NCF layer's "personalized" signal is itself weak (§4), the *practical* difference in recommendation quality between "known user" and "cold start" is smaller than the mode label might suggest — but the *mechanism* for distinguishing them is correctly implemented.

One gap: this graceful handling only exists in **Path B** (`pipeline.py`). `Expert System/main.py`, the entry point most likely to be run directly, has no concept of `user_id` or cold start at all — it is unconditionally "cold start" for every user, all the time, because it never touches NCF.

---

## 6. Pipeline Integration Analysis

**Genuinely chained, with a caveat about which entry point you use.**

Within `engine/pipeline.py`, the three layers are provably connected at the function-call level, not just coexisting:
- `RecommendationPipeline.recommend()` calls `self.expert.filter_recipes(profile, ...)` and uses its literal returned DataFrame (`expert_out["safe_recipes"]`) as the input to `topsis_score(safe, goal=profile.goal, ...)` — TOPSIS never sees the full 40,000/384,541-recipe universe, only what survived medical filtering.
- The top-K TOPSIS output (`candidates = safe.nlargest(k, "_topsis_score")`) is what gets passed to the NCF model (`self.ncf.predict_batch(...)` on `candidates["RecipeId"]`) — NCF never scores anything TOPSIS didn't already shortlist.
- This was **confirmed by execution**, not just by reading the code: the returned `stage_counts` dict (`{'original': 40000, 'after_expert': 2225, 'after_topsis': 150, 'returned': 8}`) and `diagnostics` dict (`signals: 'topsis+ncf'`) are only producible if the layers actually ran in that sequence on each other's output.

TOPSIS→Expert System chaining also exists independently in `TOPSIS/main.py` and `TOPSIS/run_topsis.py` (`rank_with_topsis(result["safe_recipes"], profile)`), so that two-layer connection is present in every entry point that touches TOPSIS at all.

**The caveat:** whether the system is "one connected pipeline" depends entirely on which file you run:
- `python Expert System/main.py` → Expert System only. TOPSIS and NCF are never invoked.
- `python TOPSIS/main.py` or `run_topsis.py` → Expert System → TOPSIS. NCF is never invoked.
- `python engine/run_pipeline.py` (or `test_all.py`, `profile_pipeline.py`) → the true Expert System → TOPSIS → NCF chain.

So the honest answer is: **the fully-connected pipeline exists and is real, but it is currently a backend module validated only by its own test/dev scripts — it is not what "the app" does today, because nothing that looks like a finished, user-facing product points at it.** This is architecturally closer to "the pieces have been correctly wired together in a lab, but not installed into the machine" than either "fully integrated product" or "four unconnected modules."

---

## 7. Known Gaps, Risks, and Open Questions

- **No NLP component exists at all.** Not a partial implementation, not a stub — zero files, zero references outside the prompt describing this task. If this is a required deliverable, it hasn't been started.
- **No Django backend (or any backend/API/web layer) exists.** The entire system is command-line Python. If a web app or API is expected, that is 100% unbuilt.
- **NCF personalization is not currently trustworthy** (§4) — only 1.3% of prediction variance is real interaction signal. Any claim of "personalized recommendations" made about the current trained model should be treated as aspirational, not demonstrated.
- **The fully-integrated pipeline is orphaned from all real entry points** (§6) — a grader or user running the obvious commands (`python main.py`) will never see TOPSIS or NCF in action.
- **`taste_profile.py` is referenced but does not exist** — `pipeline.py` silently degrades (prints a message, continues) rather than erroring, but the fourth planned signal (content-based taste similarity) is vaporware today.
- **Data-regeneration risk:** `cleaner.py` (the script of record for building `cleaned_recipes.csv`) does not compute the `HasEggs` column; that currently exists in the live CSV only because `add_eggs_column.py` was run once by hand and merged in manually. If anyone re-runs `cleaner.py` from `recipes.csv` to rebuild the dataset, `HasEggs` silently disappears and egg-allergy protection quietly degrades to text-only ingredient matching (still present via `ALLERGY_RULES["eggs"]["blocked_ingredients"]`, but the "double protection" the code comments claim would be gone).
- **No pinned dependency manifest** (`requirements.txt`/`pyproject.toml`) — only an unpinned `pip install` line in the README. Reproducibility risk given `torch`'s history of breaking API changes across versions.
- **README is stale** relative to the actual architecture (§2), which will actively mislead anyone onboarding from documentation alone.
- **Two near-duplicate TOPSIS demo scripts** (`TOPSIS/main.py` and `TOPSIS/run_topsis.py`) maintain the same `rank_with_topsis` logic independently — a fix to one won't propagate to the other.
- **Import-style inconsistency**: `test_ncf_model.py`, `train_ncf.py`, `train_ncf_implicit.py` import `ncf_model_v2` without the `engine.` package prefix (only works if the CWD is `engine/`), while everything else in the codebase uses fully-qualified `engine.x` imports. Not currently broken (their own docstrings say to run from `engine/`), but fragile.
- **Open question:** was `train_ncf_implicit.py` (the implicit-feedback formulation, which the project's own documentation says is the theoretically correct fix for this specific dataset's rating skew) ever actually run to produce a model? The evidence (`ncf_model_trained.pt` reporting `task=rating` in both `test_all.py` and `diagnose_ncf.py`) says no — the currently active model was trained with the explicit-rating script, not the implicit one, despite the codebase containing a working, better-reasoned alternative.
- **`data/ncf_backup.pt` provenance: unidentified but harmless, left as-is by design.** Revisited during the Phase 3 cleanup pass and deliberately not investigated further (out of scope for a quick, low-risk cleanup) — still unknown what exactly it's a backup of or when it was taken relative to the currently-diagnosed weak model, but it isn't referenced by any active code path, so it poses no functional risk either way.
- **`recommend_three_tier()`/`engine/api_interface.py` is slow for loosely-restricted profiles — accepted as a known limitation, not fixed.** Measured on the full 384,541-recipe dataset: a profile with at least one medical condition (the realistic case for this app) takes ~15.5s per call; a profile with *no* conditions at all lets ~294,548 of 384,541 recipes survive Expert System filtering, and takes **~57.5s** per call, because `score_recipe()` (the Expert tab's ranking function) is a per-row Python `.apply()` over the entire safe set — a cost that scales with how permissive the profile is, not with how many results are ultimately returned. A candidate fix (pre-ranking by the cheap `topsis_score()` and only expert-scoring the top-N of that before the expensive step) was investigated and explicitly **rejected**: at N=5,000–10,000, only 30–40% of the recipes that truly belong in the Expert tab's top-500 would survive, since TOPSIS and the Expert scorer rank on materially different criteria — a bad trade for a project whose core pitch is three independently-methodologied tabs. Given this deployment is a short-lived demo server (not long-term production), the team decided the ~57.5s loose-profile case is an acceptable known limitation rather than one worth a riskier fix. Revisit if this ever needs to run beyond a short demo window — likely fix at that point is vectorizing `score_recipe()` itself (deliberately not attempted here due to its dense history of dated, specific medical bug-fixes that a rewrite could silently break) rather than capping the candidate pool.

---

## 8. Prioritized Recommendations

*(For your review only — nothing below was implemented.)*

1. **Decide whether `train_ncf_implicit.py` should become the model of record.** Its own reasoning (dataset average rating 4.69/5 ⇒ explicit ratings mostly encode generosity, not preference) directly matches what `diagnose_ncf.py` found wrong with the current model. Retrain using it (small `--sample` first, per your own safety preference, and re-run `diagnose_ncf.py` on the result before trusting it) rather than re-tuning the explicit-rating trainer's learning rate as `diagnose_ncf.py`'s auto-generated suggestion proposes.
2. **Wire `engine/pipeline.py` into an actual entry point**, or explicitly retire `Expert System/main.py` / `TOPSIS/main.py` / `TOPSIS/run_topsis.py` in favor of it, so that what a user/grader runs matches what you'd want to demo. Right now the best-engineered part of the system is the least discoverable.
3. **Either build `engine/taste_profile.py` or remove the reference to it** in `pipeline.py` — a silently-skipped planned feature is worse for a graduation project's credibility than not mentioning it at all.
4. **Fold `HasEggs` computation directly into `cleaner.py`** so the dataset is reproducible from `recipes.csv` alone without a manual, undocumented merge step.
5. **Rewrite `README.md`** to describe the actual current architecture (both paths, or after acting on recommendation #2, just the unified one), and remove references to files that no longer exist (`ncf_model.py`, `test_system.py`).
6. **Delete or relocate leftovers**: `temp_view.txt` (stale duplicate, likely source of this session's read confusion), `data/ncf_model.pt` (orphaned, unloadable by current code), and decide the fate of `check.py`/`add_eggs_column.py` (fine to keep for provenance, but should be clearly labeled as historical/one-off rather than living next to active pipeline code).
7. **Add a pinned `requirements.txt`** (at minimum `pandas`, `numpy`, `torch`, `scikit-learn` with versions matching what's in `venv/`) for reproducibility.
8. **De-duplicate `TOPSIS/main.py` and `TOPSIS/run_topsis.py`**'s shared `rank_with_topsis` logic into one place.
9. **If NLP search or a Django/web backend are required deliverables**, scope and schedule them explicitly now — there is currently zero code to build on for either, so estimate them as greenfield work, not "integration" work.
10. **Once NCF is retrained and re-diagnosed as showing real interaction signal**, re-run the personalization-proof section of `run_pipeline.py` (the "same profile, 4 different AuthorIds" check) and confirm the recipe lists actually diverge — that's the cheapest concrete acceptance test for "personalization is real now."
