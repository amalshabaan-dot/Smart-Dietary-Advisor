# Taste-Profile Integration Proof — Content-Based Cold-Start Personalization

> **These are synthetic, made-up `user_id`s with a typed preference sentence entered for this test — not real registered users of this application, and not derived from anyone's actual data. They exist purely to prove the content-based taste layer differentiates between stated preferences for users the collaborative-filtering (NCF) model has never seen.**

**Component tested:** `engine/taste_profile.py` (`TasteProfile`, Sentence-BERT `all-MiniLM-L6-v2`, full-corpus build: 383,309 recipes embedded, `data/taste_profiles.npz`, 521.0 MB). **`engine/pipeline.py` was not modified** — `TasteProfile.register(user_id, preference_text)` is a new public method called directly by the test script on `pipe.taste` before `pipe.recommend(...)`, exactly as scoped and approved at Checkpoint 1/2.

**Scenario:** three synthetic `user_id`s (`999000001`, `999000002`, `999000003`), confirmed to exist in **zero** training data for the NCF model (`assert ... not in pipe.user2idx` passed for all three) — genuine cold-start users, no rating history whatsoever. The same medically-filtered candidate pool (45-year-old diabetic male, weight-loss goal — same profile as prior proofs) was used for all three:
- **Baseline** — no preference registered at all (true cold start, as it would behave today without this component).
- **User A** — registered preference: *"I love spicy Mexican food"*
- **User B** — registered preference: *"low-carb Mediterranean"*

## Result: the mechanism works correctly

| | Baseline (no preference) | User A ("spicy Mexican") | User B ("low-carb Mediterranean") |
|---|---|---|---|
| `mode` | `cold_start` | **`personalized`** | **`personalized`** |
| `diagnostics.signals` | `topsis` | **`topsis+taste`** | **`topsis+taste`** |
| `taste_spread` | — (not computed) | 0.3632 | 0.3012 |

The "Taste profiles not found" message is gone — pipeline startup now prints `Taste profiles loaded | 0 users` (correct: 0 *registered* users at load time is expected, since registration happens per-session, not from the on-disk cache — see Checkpoint 2 design note). Once `register()` is called, `mode` flips from `cold_start` to `personalized` and `signals` includes `+taste`, with zero errors.

## Top-5 recommendations

| Rank | Baseline (no preference) | User A ("spicy Mexican") | User B ("low-carb Mediterranean") |
|---|---|---|---|
| 1 | Asil's Chicken, Tomato and Bean Casserole | Marinated Shrimp in Halved Avocados | White Chili |
| 2 | Marinated Shrimp in Halved Avocados | Fish and Veggies: for the steamer | Crock Pot Chicken Veggie Melange |
| 3 | White Chili | Chili with Beans | Seafood Saute |
| 4 | Bob's White Chili | Ken's White Chili | Fish Roast with Herby Mashed Potatoes |
| 5 | Cocktail De Camarones | Bob's White Chili | Chicken With Black Bean Salsa |

Both preference-driven lists diverge from the no-preference baseline (User A shares 2/5 with baseline, User B shares 1/5) and from each other (0/5 exact recipes in common between A and B) — registering a preference measurably changes the outcome, it isn't a no-op.

## Cross-check: is the divergence a real signal, or coincidence?

For every recipe actually shown, we computed **both** users' raw content-similarity score against it (not just which list it landed in):

| Recipe | Score vs. "spicy Mexican" (A) | Score vs. "low-carb Mediterranean" (B) | Shown to A? | Shown to B? |
|---|---|---|---|---|
| Marinated Shrimp in Halved Avocados | **0.4438** | 0.2210 | yes | |
| Fish and Veggies: for the steamer | **0.4312** | 0.2453 | yes | |
| Chili with Beans | **0.4421** | 0.2444 | yes | |
| Ken's White Chili | **0.4162** | 0.3026 | yes | |
| Bob's White Chili | **0.3936** | 0.2916 | yes | |
| White Chili | 0.3723 | **0.3837** | | yes |
| Crock Pot Chicken Veggie Melange | 0.2359 | **0.3477** | | yes |
| Seafood Saute | **0.3340** | 0.3155 | | yes |
| Fish Roast with Herby Mashed Potatoes | **0.3516** | 0.3253 | | yes |
| Chicken With Black Bean Salsa | **0.4023** | 0.3867 | | yes |

**All 5 recipes shown to User A score higher against "spicy Mexican" than against "low-carb Mediterranean"** — a clean, internally consistent 5/5 separation. **User B's list is mixed**: only 2 of the 5 recipes shown actually score higher on "Mediterranean" than "Mexican" in isolation; the other 3 were still selected because the pipeline blends taste with TOPSIS nutritional fit at **50/50 weight** when only those two signals are active (`w_topsis=0.4`, `w_taste=0.4`, re-normalized to 50/50 once NCF drops out for an unknown user) — so a recipe with excellent nutritional alignment can outrank one with a purer cuisine match.

## Honest Verdict

**The plumbing is proven correct and error-free:** `register()` → `knows()` → `score()` → blended `_final_score` → `mode`/`signals` all behave exactly as designed, end to end, for genuine cold-start users the NCF layer cannot touch. This closes the gap `pipeline.py` was already printing a warning about.

**The semantic result is mixed, not a clean win — reporting it as such rather than overstating it:**
- User A's ("spicy Mexican") recommendations show a clean, consistent embedding signal (5/5 internal consistency check), though the actual dish names returned (shrimp, fish, bean chili) read as generically Latin/protein-forward rather than distinctly "spicy Mexican" to a human eye — neither user's list surfaces obviously cuisine-branded dishes (e.g. tacos, enchiladas, tabbouleh, hummus).
- User B's ("low-carb Mediterranean") result is weaker: 3 of 5 shown recipes actually score *better* against the *other* user's preference in isolation, and only got selected because nutritional (TOPSIS) fit pulled them up in the final 50/50 blend.
- The most likely honest explanation: the candidate pool reaching the taste layer is already narrowed to 150 TOPSIS finalists drawn from a diabetic/weight-loss-filtered safe set — a nutritionally homogeneous slice (high-protein, low-sugar, low-sodium) with limited cuisine diversity to begin with, so there may simply not be many strongly-Mediterranean or strongly-Mexican dishes left in the pool for the taste signal to surface distinctly, and the default 50/50 taste/TOPSIS weighting lets nutrition dominate individual picks.
- This is a **usable, real signal (not random noise)** — but not yet a demonstration that a stated cuisine preference reliably surfaces recognizably on-cuisine dishes under strict medical filtering. That would be a fair thing to test further (e.g. a less medically-restrictive profile, or a higher `w_taste` weight) before presenting this as "solved" rather than "working as designed and worth tuning."

## Safety Confirmation

`md5sum` of `ncf_model_trained.pt`, `ncf_encoders.json`, `ncf_backup.pt`, both `*_PRE_IMPLICIT_BACKUP*` files, and both `implicit_trained`/`implicit_full` files: **identical before and after this test** — no NCF or model file was touched. `pipeline.py` and `run_pipeline.py` were not modified.
