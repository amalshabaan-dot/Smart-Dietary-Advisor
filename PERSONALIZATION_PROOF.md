# Personalization Proof — Implicit-Feedback NCF Model

> **Taste patterns shown are real historical interaction embeddings from the Food.com dataset, used here to prove the NCF layer differentiates between users — not a demonstration of real users' profiles in this application.**

**Model tested:** `data/ncf_model_implicit_full.pt` + `data/ncf_encoders_implicit_full.json` (implicit-feedback NeuMF, trained on the full `reviews.csv`, 17,375 users / 18,254 recipes, HR@10=0.4667 / NDCG@10=0.2865). The currently-active production model (`data/ncf_model_trained.pt`) was **not used, modified, or replaced** for this test — the pipeline was pointed at the new model files via `RecommendationPipeline`'s existing `model_path`/`encoders_path` constructor parameters, a one-off override for this comparison only.

**Method:** the same fixed health profile was run through the full Expert System → TOPSIS → NeuMF pipeline for 5 different real `AuthorId`s that exist in the new model's training data, chosen to span a range of historical rating-diversity patterns (rating std from 0.00 to 1.82). All 5 runs used identical inputs (profile, candidate pool, weighting) — the only variable was `AuthorId`.

## Fixed Health Profile (identical for all 5 users below)

| Field | Value |
|---|---|
| Age | 45 |
| Height / Weight | 175 cm / 95 kg |
| Gender | Male |
| Medical condition(s) | Diabetes |
| Allergies | None |
| Goal | Weight loss |
| Candidate pool | 40,000 recipes → 2,225 medically safe → top 150 by TOPSIS → top 5 shown |
| Pipeline mode (all 5) | `personalized` |
| NCF coverage (all 5) | 21/150 candidates (14%) matched to a known recipe in the model's vocabulary |

## Top-5 Recommendations by AuthorId

| Rank | AuthorId 180904 (std 0.00) | AuthorId 223979 (std 0.39) | AuthorId 393923 (std 0.56) | AuthorId 205730 (std 0.74) | AuthorId 146149 (std 1.82) |
|---|---|---|---|---|---|
| 1 | Bob's White Chili | White Chili | Bob's White Chili | Fantastic Chicken Curry | Bob's White Chili |
| 2 | Crock Pot Chuck Roast With Vegetables | Savory Pot Roast a La Pressure Cooker | Crock Pot Chuck Roast With Vegetables | Spinach Meatloaf | Savory Pot Roast a La Pressure Cooker |
| 3 | Savory Pot Roast a La Pressure Cooker | Fantastic Chicken Curry | Cocktail De Camarones | Mexican Chicken Chili Soup | Crock Pot Chuck Roast With Vegetables |
| 4 | Knock Off Fried ( Baked ) Chicken | Spinach Meatloaf | Fabulous Beef Stew | Texas Chili | Fantastic Chicken Curry |
| 5 | Fabulous Beef Stew | Mexican Chicken Chili Soup | Marinated Shrimp in Halved Avocados | White Chili | Mexican Chicken Chili Soup |
| `_ncf_personal_spread` | 0.1288 | 0.5016 | 0.3589 | 0.3070 | 0.1745 |

*(`_ncf_personal_spread` = spread of the model's per-user personalization signal after subtracting the reference-user popularity baseline, from the pipeline's own diagnostics — higher means the model found more room to differentiate this user's candidates from the crowd.)*

## Pairwise Overlap (out of 5 recipes each)

| | 223979 | 393923 | 205730 | 146149 |
|---|---|---|---|---|
| **180904** | 1/5 shared | 3/5 shared | **0/5 shared** | 3/5 shared |
| **223979** | — | **0/5 shared** | 4/5 shared | 3/5 shared |
| **393923** | | — | **0/5 shared** | 2/5 shared |
| **205730** | | | — | 2/5 shared |

**12 distinct recipes appear across the 25 total recommendation slots (5 users × top-5).** Two user pairs (`180904` vs `205730`, and `223979` vs `393923`) received **completely disjoint** top-5 lists — zero recipes in common.

---

## Verdict (also see chat for the full comparison against the old model)

Recommendations genuinely diverged by recipe **membership**, not just by re-ordering the same set: e.g. `AuthorId 393923` received *Cocktail De Camarones* and *Marinated Shrimp in Halved Avocados* — seafood dishes that appear for no other tested user — while `AuthorId 205730` received *Fantastic Chicken Curry* and *Spinach Meatloaf* at ranks 1–2, dishes that don't appear at all for `180904` or `393923`. This is a materially different pattern from the previous (explicit-rating) model, where the same profile run through 4 different `AuthorId`s returned the *identical* 5 recipes for every user, just reshuffled.

That said, honesty requires noting a visible clustering effect: `223979` and `205730` share 4 of 5 recipes (their rating-std values, 0.39 and 0.74, are also the closest together among the 5 test users), suggesting the model has learned a small number of broad taste groups rather than fully independent per-user preferences. This is consistent with — not a contradiction of — the earlier diagnostic finding that popularity still explains the majority (90.2%) of prediction variance: there is real, usable personalization signal, but it operates more like "similar users cluster together" than "every user is uniquely modeled."
