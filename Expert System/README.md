````markdown
# Smart Dietary Advisor — AI/ML Core

قسم الذكاء الاصطناعي — مشروع السنة الرابعة 2024-2025

> **Production entry point:** external callers (e.g. the Django backend) should use `engine/api_interface.py`'s `get_recommendations()` — the various `main.py` files in this repo are legacy/demo CLI scripts, not the production integration path. See the project root [`README.md`](../README.md) for the full project overview, current status, and teammate integration notes.

---

## Real Architecture

Four layers, chained through `engine/pipeline.py`'s `RecommendationPipeline`:

```
UserProfile
    │
    v
[1] Expert System (filtering_engine.py)
    24 medical conditions, 40+ combination rules, halal filter, 6 allergy
    types — absolute medical safety, no recipe passes without clearing this.
    │
    v
[2] TOPSIS (../TOPSIS/topsis_model.py)
    Multi-criteria nutritional ranking, goal-weighted (weight loss, muscle
    gain, heart health, etc.) — ranks what Expert System already deemed safe.
    │
    v
[3] Personalization
    known user (has NCF training history)  -> NeuMF (ncf_model_v2.py)
    new/cold-start user (no rating history) -> TasteProfile (Sentence-BERT
                                                content-similarity matching)
    │
    v
RecommendationPipeline.recommend_three_tier()
    -> "expert_system" tab (top 500, by _expert_score)
    -> "topsis" tab        (top 500, by _topsis_score)
    -> "recommendations" tab (top 30, personalized)
```

### NCF: explicit-vs-implicit history

The first trained NCF model (`data/ncf_model_trained.pt`) used explicit rating prediction and was diagnosed as producing near-identical recommendations for every user — only 1.3% of its prediction variance was genuine per-user interaction, the rest was recipe popularity and per-user rating generosity (see `../PROJECT_STATUS_REPORT.md` §4). It was retrained in implicit-feedback mode (`engine/train_ncf_implicit.py`, He et al. 2017 formulation) as `data/ncf_model_implicit_full.pt`, which `pipeline.py` now loads by default and which shows real, measurable divergence between users (`../PERSONALIZATION_PROOF.md`). The old model file is kept on disk deliberately, as the documented baseline every comparison in the project's reports refers to by that exact name — do not delete or rename it.

### TasteProfile: why it exists

NCF can only personalize for users who already have rating history in the training data — a fundamental limitation of collaborative filtering, not a bug. `engine/taste_profile.py` covers the opposite case: a brand-new user with a stated free-text preference (e.g. "I love spicy Mexican food") gets ranked by Sentence-BERT cosine similarity between their preference text and each recipe's ingredient list, entirely independent of any rating history. See `../TASTE_PROFILE_PROOF.md` for the (honestly-reported, partially-mixed) evidence of how well this works today.

---

## Setup & Running

```bash
pip install -r ../requirements.txt
```

Run the regression suite (from `engine/`):
```bash
python test_all.py
```
Expects `10/10` passing.

Call the pipeline directly for a local check (from `engine/`):
```python
import sys; sys.path.insert(0, "..")
from engine.api_interface import get_recommendations

result = get_recommendations(
    age=45, height=175, weight=95, gender="male",
    conditions=["diabetes"], goal="weight_loss",
)
```

For interactive manual testing only (not production use — see the top of this file), `python main.py` or `python main.py --demo` still run the older Expert-System-only CLI.

---

## `engine/` Overview

See [`../ENGINE_FILES_GUIDE.md`](../ENGINE_FILES_GUIDE.md) for a full per-file purpose/status breakdown, including a dedicated explanation of why the NCF-related logic is split across 7 separate files rather than one. In short:
- `filtering_engine.py`, `rule_builder.py`, `scorer.py` — the Expert System.
- `pipeline.py` — orchestrates Expert System → TOPSIS → personalization; `api_interface.py` — the external-facing wrapper around it.
- `ncf_model_v2.py`, `train_ncf.py` / `train_ncf_implicit.py`, `diagnose_ncf.py`, `test_ncf_model.py` — the NCF model, its two training strategies, its diagnostic tool, and its unit test, each independently runnable.
- `taste_profile.py` — the cold-start content-based layer.
- `preference_learner.py`, `run_pipeline.py`, `profile_pipeline.py`, `demo_users.py`, `test_all.py` — supporting/dev/presentation tooling.

---

## Known Limitations

Stated plainly rather than glossed over — full detail in the linked reports:

- **Performance for loosely-restricted profiles:** a profile with at least one medical condition responds in ~15.5s; a profile with no conditions at all (far more recipes survive Expert System filtering) takes ~57.5s per call. A candidate fix was investigated and deliberately rejected as too risky to result quality. See `../PROJECT_STATUS_REPORT.md` §7.
- **Cold-start taste matching is a real but imperfect signal** — it reliably changes recommendations per stated preference, but doesn't yet reliably surface recognizably on-cuisine dishes under strict medical filtering. See `../TASTE_PROFILE_PROOF.md`'s honest verdict section.
- **NCF personalization reflects small taste clusters, not fully independent per-user modeling** — popularity still explains the majority of prediction variance even in the retrained model. See `../PERSONALIZATION_PROOF.md`.

---

## Medical Conditions Supported (24 conditions)

| Category | Conditions |
|----------|---------|
| Cardiovascular | Hypertension, Heart Disease, High Cholesterol |
| Endocrine | Diabetes, Hypothyroidism, Hyperthyroidism, PCOS |
| Digestive | GERD, IBS, Crohn's Disease, Constipation, Hepatitis |
| Kidney & Joints | Chronic Kidney Disease, Gout, Osteoporosis |
| Blood & Weight | Anemia, Obesity, Underweight |
| Intolerances | Gluten Intolerance, Lactose Intolerance |
| Special | Pregnancy, Asthma |

Plus 40+ documented combination rules (e.g. diabetes + hypertension) where the stricter limit always wins, each with a cited clinical rationale.

## Allergies Supported (6 types)

Peanuts / Tree Nuts, Milk and Dairy, Eggs, Seafood, Soy, Gluten

## Medical Sources

| Source | Applies To |
|--------|--------|
| ADA Standards of Care 2025 | Diabetes |
| AHA/ACC Guidelines 2025 | Heart Disease, Hypertension |
| WHO Guidelines 2023 | Hypertension, General |
| NKF/KDIGO Guidelines 2024 | Chronic Kidney Disease |
| ACG Clinical Guidelines 2022-2023 | GERD, IBS, Crohn's |
| ACOG Guidelines 2021 | Pregnancy |
| ESPEN Guidelines 2019 | Elderly Nutrition |
| NOF + AACE 2020 | Osteoporosis |
| ACR Guidelines 2020 | Gout |
| GINA 2024 | Asthma |
````
