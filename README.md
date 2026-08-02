# Smart Dietary Advisor

An AI-powered dietary recommendation system that filters recipes for medical safety, ranks them by nutritional balance, and personalizes the final picks — combining a rule-based Expert System, TOPSIS multi-criteria ranking, Neural Collaborative Filtering (NCF), and content-based (Sentence-BERT) matching for users with no rating history.

This file is the entry point for anyone new to the project — grader, teammate, or future you. For AI/ML implementation detail, see [`Expert System/README.md`](Expert%20System/README.md).

---

## Architecture

```
                         UserProfile (age, conditions, allergies, goal, ...)
                                        │
                                        v
                        ┌───────────────────────────────┐
                        │   [1] Expert System            │  medical safety filter
                        │   filtering_engine.py           │  384,541 -> few thousand
                        └───────────────────────────────┘
                                        │
                                        v
                        ┌───────────────────────────────┐
                        │   [2] TOPSIS                    │  multi-criteria nutritional
                        │   topsis_model.py                │  ranking (goal-weighted)
                        └───────────────────────────────┘
                                        │
                                        v
                        ┌───────────────────────────────┐
                        │   [3] Personalization            │
                        │   known user   -> NCF            │  collaborative filtering
                        │   new/cold-start -> TasteProfile │  Sentence-BERT similarity
                        └───────────────────────────────┘
                                        │
                                        v
                    RecommendationPipeline.recommend_three_tier()
                                        │
                ┌───────────────────────┼───────────────────────┐
                v                       v                       v
        "expert_system" tab     "topsis" tab          "recommendations" tab
        top 500, medical        top 500, nutritional   top 30, personalized
        score ranking           balance ranking         (NCF or TasteProfile)
```

The three tabs above are exactly what a mobile/web frontend would show as three separate sections, all produced by a single call to the production entry point (see below).

---

## Repository structure

```
Smart-Dietary-Advisor/
├── Expert System/          AI/ML core — Expert System, TOPSIS integration, NCF,
│   ├── core/                TasteProfile, and the production API surface.
│   ├── rules/                See Expert System/README.md for details.
│   ├── engine/               engine/api_interface.py is the production entry point.
│   ├── ui/                   engine/ file-by-file breakdown: ENGINE_FILES_GUIDE.md
│   ├── data/                 (recipe/review datasets, trained models — not all
│   │                          committed; see .gitignore)
│   └── main.py               LEGACY/DEMO CLI only — see "Production entry point" below
├── TOPSIS/                  The TOPSIS algorithm (topsis_model.py) plus two
│   ├── topsis_model.py       legacy/demo CLI scripts (main.py, run_topsis.py) that
│   ├── main.py                predate the full pipeline — not production entry points.
│   └── run_topsis.py
├── backend/                 NOT YET PRESENT — Django backend (Noor), to be added.
├── frontend/ / NLP          NOT YET PRESENT — query-parser / client app (Haidi /
│                              mobile team), to be added.
├── requirements.txt
├── PROJECT_STATUS_REPORT.md         Full architecture audit, file inventory, honest
│                                      findings on every component (start here for depth)
├── ENGINE_FILES_GUIDE.md            Per-file purpose/status for everything in engine/
├── PERSONALIZATION_PROOF.md         Evidence the NCF layer differentiates real users
└── TASTE_PROFILE_PROOF.md           Evidence the cold-start taste layer works, with
                                        an honest account of its mixed results
```

`backend/` and any frontend/NLP directories don't exist in this repository yet — they're listed here to show where they're expected to go once Noor's and Haidi's work is integrated.

---

## The one production entry point

**`Expert System/engine/api_interface.py`'s `get_recommendations()` function is the only supported integration point for external callers.**

`Expert System/main.py`, `TOPSIS/main.py`, and `TOPSIS/run_topsis.py` are legacy/demo CLI scripts kept for quick manual testing during development — each carries an explicit `LEGACY / DEMO SCRIPT` comment at the top of the file. None of them include NCF or TasteProfile personalization, and **none of them should ever be imported by other code** (Django views, other services, anything) — they exist to be run directly from the command line for a quick manual check, not to be depended on programmatically. If you need recommendations from code, always go through `get_recommendations()`.

### Contract

```python
from engine.api_interface import get_recommendations

result = get_recommendations(
    age: int, height: float, weight: float, gender: str,
    conditions: list[str] = None,       # e.g. ["diabetes", "hypertension"]
    allergies: list[str] = None,        # e.g. ["peanuts", "milk"]
    preferences: list[str] = None,      # e.g. ["vegetarian"]
    goal: str = None,                   # e.g. "weight_loss"
    activity_level: str = "light",
    meal_type: str = "any",
    pregnant: bool = False,
    user_id: int = None,                # your app's own user ID
    taste_preference_text: str = None,  # free text, for cold-start users
    expert_n: int = 500, topsis_n: int = 500, final_n: int = 30,
)
```

Returns a plain, JSON-serializable `dict`:
```python
{
    "expert_system":   list[dict],  # top `expert_n` recipes, medical/nutritional score
    "topsis":          list[dict],  # top `topsis_n` recipes, TOPSIS ranking
    "recommendations": list[dict],  # top `final_n` recipes, personalized
    "mode":            str,         # "personalized" | "cold_start" | "no_results"
    "diagnostics":     dict,
    "warnings":        list[str],
}
```

All inputs and outputs are plain Python types (`dict`/`str`/`int`/`float`/`bool`/`list`) — no project-specific classes to import. The first call loads the full recipe dataset and trained models once (~38 seconds); every call after that reuses the same in-memory instance and is fast. See the docstring in `api_interface.py` for the full usage example and threading caveat.

---

## Current status (honest summary — see `PROJECT_STATUS_REPORT.md` for full depth)

**Done and verified:**
- Expert System: 24 medical conditions, 40+ combination rules, halal + 6-allergy filtering.
- TOPSIS: goal-weighted multi-criteria nutritional ranking.
- NCF: retrained in implicit-feedback mode after diagnosing the original explicit-rating model as producing near-identical recommendations for every user (1.3% real interaction signal). The current model shows real, measurable per-user divergence (see `PERSONALIZATION_PROOF.md`).
- TasteProfile: Sentence-BERT content-based matching for cold-start users with no rating history — proven to change recommendations per stated preference (see `TASTE_PROFILE_PROOF.md`).
- Three-tier output (`expert_system` / `topsis` / `recommendations`) wired through a single production entry point, `get_recommendations()`.

**Known limitations, not hidden:**
- **Performance:** a medical profile with at least one condition responds in ~15.5s; a profile with *no* conditions at all (which lets far more recipes through Expert System filtering) takes ~57.5s per call. A candidate fix (capping how many recipes get expert-scored) was investigated and rejected because it would have hidden 60–70% of the recipes that genuinely belong in the Expert System tab — a bad trade against a short-lived demo deployment. Documented in `PROJECT_STATUS_REPORT.md` §7.
- **Cold-start taste personalization is a real but imperfect signal:** it reliably changes recommendations per stated preference, but doesn't yet reliably surface recognizably on-cuisine dishes under strict medical filtering — see `TASTE_PROFILE_PROOF.md`'s honest verdict.
- **NCF personalization reflects small taste clusters, not fully independent per-user modeling** — popularity still explains the majority of prediction variance. Real, but not "true 1-to-1 personalization."
- **No Django backend and no NLP query-parser exist in this repository yet** — both are being built independently by teammates and are not wired into this system. See "For teammates" below.

---

## For teammates

### Noor (Django backend)
Import and call `get_recommendations()` from `Expert System/engine/api_interface.py` — see the contract above. It's synchronous and can be slow for loosely-restricted profiles (up to ~57.5s — see "Known limitations"), so plan your view/task architecture accordingly (e.g. an async task queue rather than a request that must return quickly). Call `get_recommendations()` (or `api_interface.init()`) once at server startup if you want the ~38s one-time load to happen before the first real user request rather than during it.

### Haidi (NLP query-parser)
Your `query_parser.py` component is being developed independently and is **not yet wired into this pipeline**. When integration happens, the expected shape is: your parser takes a natural-language query and extracts structured filter parameters that map onto the same fields `get_recommendations()` already accepts — medical conditions, allergies, dietary goal, and meal type. There's no code today that calls your component or consumes its output; this is a description of the intended future integration point, not a working connection.

Both integrations are independent, in-progress work — nothing in this repository currently calls Django or NLP code, and nothing in those components currently calls this one.

---

## How to run it

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Quick local check (from `Expert System/engine/`):
```python
import sys; sys.path.insert(0, "..")
from engine.api_interface import get_recommendations

result = get_recommendations(
    age=45, height=175, weight=95, gender="male",
    conditions=["diabetes"], goal="weight_loss",
)
print(result["mode"], len(result["recommendations"]))
```

To run the regression suite: `cd "Expert System/engine" && python test_all.py` (expects 10/10 to pass).

---

## Further reading

- [`Expert System/README.md`](Expert%20System/README.md) — AI/ML architecture detail, medical rule coverage, `engine/` overview.
- [`PROJECT_STATUS_REPORT.md`](PROJECT_STATUS_REPORT.md) — full architecture audit and file inventory.
- [`ENGINE_FILES_GUIDE.md`](ENGINE_FILES_GUIDE.md) — per-file purpose and status for everything in `engine/`.
- [`PERSONALIZATION_PROOF.md`](PERSONALIZATION_PROOF.md), [`TASTE_PROFILE_PROOF.md`](TASTE_PROFILE_PROOF.md) — evidence behind the personalization claims above.
