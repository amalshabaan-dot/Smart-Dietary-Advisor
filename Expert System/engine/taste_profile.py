"""
taste_profile.py — Content-Based Taste Matching (Sentence-BERT)

المشكلة اللي بيحلها:
    NeuMF بيشتغل بس للمستخدمين المعروفين (عندهم تقييمات سابقة بـ reviews.csv).
    مستخدم جديد تماماً (cold start) ما إله embedding بالموديل، وهاي مش قابلة
    للحل بإعادة تدريب — قيد أساسي بالـ collaborative filtering، مو bug.

    هالوحدة بتعطي بديل: تشبيه دلالي (semantic similarity) بين نص تفضيل
    المستخدم الحر (مثلاً "بحب الدجاج المشوي والخضار") وقائمة مكونات كل وصفة،
    عبر Sentence-BERT (all-MiniLM-L6-v2). ما في تدريب هون — بس embedding
    جاهز من نموذج مُدرَّب مسبقاً، وتشابه جيب-تمام (cosine similarity).

الواجهة المتوقَّعة من engine/pipeline.py (لا تُغيَّر):
    TasteProfile.load(path) -> TasteProfile
    self.taste.user_index                      (len() فقط)
    self.taste.knows(user_id) -> bool
    self.taste.score(user_id, candidates_df) -> np.ndarray

ملاحظة تصميم مهمة: user_index مؤقت بالذاكرة فقط، غير محفوظ بملف الكاش.
الكاش (--build) بيحسب embeddings الوصفات فقط (الجزء المكلف، مرة وحدة).
تسجيل تفضيل مستخدم (register) رخيص (جملة قصيرة وحدة) وبيصير وقت الطلب،
مو وقت البناء — بما يتوافق مع طبيعة cold start (مستخدم جديد كل مرة).

الاستخدام:
    python taste_profile.py --build
    python taste_profile.py --build --limit 8000     # عيّنة عشوائية للتجربة
"""

import argparse
import ast
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
SANITY_PREFERENCE = "I like grilled chicken and vegetables"


def _parse_ingredients(raw) -> list:
    """
    IngredientsList بملف الـ CSV محفوظ كنص خام يمثّل قائمة بايثون، مثل:
        "['chicken', 'garlic', 'olive oil']"
    يرجع [] لو فارغ أو غير قابل للتحليل (بدل ما يرمي خطأ).
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return []
    try:
        parsed = ast.literal_eval(str(raw))
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
        return []
    except (ValueError, SyntaxError):
        return []


def _ingredients_to_text(ingredients: list) -> str:
    return ", ".join(ingredients)


class TasteProfile:
    """
    embeddings الوصفات (ثابتة، من --build) + تسجيل مستخدمين وقت التشغيل
    (register) + تشابه جيب-تمام بينهم (score).
    """

    def __init__(self, recipe_ids: np.ndarray, recipe_embeddings: np.ndarray,
                 model_name: str = DEFAULT_MODEL_NAME):
        self.recipe_ids = np.asarray(recipe_ids, dtype=np.int64)
        self.recipe_embeddings = np.asarray(recipe_embeddings, dtype=np.float32)
        self.model_name = model_name

        # RecipeId -> صف بمصفوفة الـ embeddings، بحث O(1)
        self._id_to_row = {int(rid): i for i, rid in enumerate(self.recipe_ids)}

        # تسجيلات المستخدمين — مؤقتة بالذاكرة فقط، غير محفوظة بالكاش
        self.user_index = {}

        self._model = None   # تحميل كسول (lazy) — بس وقت الحاجة الفعلية لـ register

    # ──────────────────────────────────────────────────────
    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    # ──────────────────────────────────────────────────────
    def register(self, user_id: int, preference_text: str) -> None:
        """
        يسجّل تفضيل نصي حر لمستخدم (جديد عادةً، بلا تاريخ تقييمات).
        يُستدعى من المستدعي (pipeline caller) قبل recommend()، وليس من
        داخل pipeline.py نفسه — انظر التعليق بالأعلى.
        """
        model = self._get_model()
        emb = model.encode([str(preference_text)],
                           normalize_embeddings=True,
                           convert_to_numpy=True)[0]
        self.user_index[int(user_id)] = emb.astype(np.float32)

    # ──────────────────────────────────────────────────────
    def knows(self, user_id) -> bool:
        return int(user_id) in self.user_index

    # ──────────────────────────────────────────────────────
    def score(self, user_id, candidates: pd.DataFrame) -> np.ndarray:
        """
        تشابه جيب-تمام بين تفضيل المستخدم المسجَّل وكل وصفة مرشَّحة.
        الوصفات اللي ما إلها embedding (مثلاً IngredientsList فاضي/غير
        قابل للتحليل وقت --build) تاخد متوسط المعروفة (حياد، مو صفر) —
        نفس أسلوب معالجة النقص المستخدم أصلاً بـ pipeline.py لـ NCF.
        """
        user_emb = self.user_index[int(user_id)]
        recipe_ids = candidates["RecipeId"].astype("int64").to_numpy()
        rows = np.array([self._id_to_row.get(int(r), -1) for r in recipe_ids])
        known = rows >= 0

        sims = np.zeros(len(candidates), dtype=np.float32)
        if known.any():
            sims[known] = self.recipe_embeddings[rows[known]] @ user_emb
            sims[~known] = sims[known].mean()
        return sims

    # ──────────────────────────────────────────────────────
    def save(self, path) -> None:
        np.savez_compressed(
            path,
            recipe_ids=self.recipe_ids,
            recipe_embeddings=self.recipe_embeddings,
            model_name=np.array(self.model_name),
        )

    # ──────────────────────────────────────────────────────
    @classmethod
    def load(cls, path) -> "TasteProfile":
        data = np.load(path, allow_pickle=False)
        model_name = str(data["model_name"])
        return cls(
            recipe_ids=data["recipe_ids"],
            recipe_embeddings=data["recipe_embeddings"],
            model_name=model_name,
        )


# ══════════════════════════════════════════════════════════════
# --build CLI
# ══════════════════════════════════════════════════════════════

def _load_recipes(recipes_path, limit, seed):
    print(f"Reading recipes from: {recipes_path}")
    df = pd.read_csv(recipes_path, low_memory=False,
                     usecols=["RecipeId", "Name", "IngredientsList"])
    print(f"  Total recipes in file: {len(df):,}")

    if limit and limit < len(df):
        df = df.sample(n=limit, random_state=seed).reset_index(drop=True)
        print(f"  Random sample (seed={seed}): {len(df):,} recipes "
              f"(NOT the first N rows — avoids category bias)")
    return df


def _build_texts(df):
    print("Parsing IngredientsList...")
    ingredients = df["IngredientsList"].apply(_parse_ingredients)
    texts = ingredients.apply(_ingredients_to_text)

    empty_mask = texts.str.len() == 0
    n_empty = int(empty_mask.sum())
    if n_empty:
        print(f"  Skipping {n_empty:,} recipes with empty/unparseable IngredientsList")

    kept = df.loc[~empty_mask].reset_index(drop=True)
    kept_texts = texts.loc[~empty_mask].reset_index(drop=True)
    print(f"  Recipes to embed: {len(kept):,}")
    return kept, kept_texts


def _print_sanity_check(model, taste: TasteProfile, recipes_df: pd.DataFrame,
                        preference_text: str, top_n: int = 5):
    print()
    print("=" * 62)
    print(f"Sanity check — preference: \"{preference_text}\"")
    print("=" * 62)

    pref_emb = model.encode([preference_text], normalize_embeddings=True,
                            convert_to_numpy=True)[0]
    sims = taste.recipe_embeddings @ pref_emb

    id_to_name = dict(zip(recipes_df["RecipeId"], recipes_df["Name"]))
    order = np.argsort(sims)

    print(f"\nTop {top_n} most similar recipes:")
    for rank, i in enumerate(order[::-1][:top_n], 1):
        rid = int(taste.recipe_ids[i])
        print(f"  {rank}. {id_to_name.get(rid, '?')}  (sim={sims[i]:.4f})")

    print(f"\nBottom {top_n} least similar recipes:")
    for rank, i in enumerate(order[:top_n], 1):
        rid = int(taste.recipe_ids[i])
        print(f"  {rank}. {id_to_name.get(rid, '?')}  (sim={sims[i]:.4f})")
    print()


def build(args):
    df = _load_recipes(args.recipes, args.limit, args.seed)
    kept, texts = _build_texts(df)

    if len(kept) == 0:
        print("No recipes with usable ingredients — aborting.")
        sys.exit(1)

    print(f"\nLoading model: {args.model_name} ...")
    t0 = time.time()
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model_name)
    print(f"  Model ready in {time.time()-t0:.1f}s "
          f"(embedding dim: {model.get_sentence_embedding_dimension()})")

    print(f"\nEncoding {len(texts):,} ingredient lists "
          f"(batch_size={args.batch_size})...")
    t0 = time.time()
    embeddings = model.encode(
        texts.tolist(),
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    dt = time.time() - t0
    rate = len(texts) / dt if dt > 0 else 0.0
    print(f"  Encoded {len(texts):,} recipes in {dt:.1f}s "
          f"({rate:.1f} recipes/sec)")

    taste = TasteProfile(
        recipe_ids=kept["RecipeId"].astype("int64").to_numpy(),
        recipe_embeddings=embeddings,
        model_name=args.model_name,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    taste.save(out_path)
    size_mb = out_path.stat().st_size / (1024 ** 2)
    print(f"\nSaved -> {out_path}  ({size_mb:.1f} MB)")

    _print_sanity_check(model, taste, kept, args.sanity_text)


def main():
    ap = argparse.ArgumentParser(
        description="Build content-based taste-matching embeddings "
                    "(Sentence-BERT) for cold-start recommendations.")
    ap.add_argument("--build", action="store_true", help="Build/rebuild the embedding cache")
    ap.add_argument("--recipes", default="../data/cleaned_recipes.csv")
    ap.add_argument("--out", default="../data/taste_profiles.npz")
    ap.add_argument("--limit", type=int, default=None,
                    help="Random sample of this many recipes instead of the "
                         "full dataset (for quick trial runs). Not the first "
                         "N rows — a random sample so ingredient diversity "
                         "isn't biased toward whatever category sorts first.")
    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed for --limit sampling (reproducibility)")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
    ap.add_argument("--sanity_text", default=SANITY_PREFERENCE,
                    help="Preference string used for the post-build sanity check")
    args = ap.parse_args()

    if args.build:
        build(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
