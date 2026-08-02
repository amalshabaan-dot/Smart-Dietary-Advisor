"""
train_ncf.py - تدريب NeuMF على reviews.csv

الاستخدام (من مجلد engine):
    python train_ncf.py --reviews "../data/reviews.csv" --epochs 5

ملاحظة: التدريب يحتاج reviews.csv فقط.
recipes.csv مش مطلوبة هون لأن NeuMF يتعلم من (user, recipe, rating).

⚠️ حالة حالية: هاد السكريبت (صيغة "توقّع قيمة التقييم" الصريحة) هو اللي
   أنتج data/ncf_model_trained.pt — الموديل القديم الأضعف (1.3% تفاعل
   حقيقي فقط، انظر PROJECT_STATUS_REPORT.md §4). لم يعد الموديل
   الافتراضي المستخدَم بـ pipeline.py منذ الإصلاح الأخير — الافتراضي
   الحالي هو الموديل الناتج من train_ncf_implicit.py. هذا الملف باقٍ
   للمرجعية/المقارنة فقط، مو للتدريب الفعلي القادم.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ncf_model_v2 import NCFRecommender

# أسماء الأعمدة في reviews.csv تبعكم
USER_COL = "AuthorId"
ITEM_COL = "RecipeId"
RATING_COL = "Rating"


def load_reviews(reviews_path, min_reviews_per_user=3, sample_size=None):
    print("Reading reviews...")

    # usecols مهم: الملف 500 MB، هيك منقرا 3 أعمدة بس
    df = pd.read_csv(reviews_path, usecols=[USER_COL, ITEM_COL, RATING_COL])
    print(f"  Total reviews: {len(df):,}")

    df = df.dropna(subset=[USER_COL, ITEM_COL, RATING_COL])

    # rating = 0 يعني "مراجعة بدون نجوم" مو تفضيل حقيقي
    df = df[df[RATING_COL] > 0]
    print(f"  After removing empty/zero ratings: {len(df):,}")

    # مستخدم عنده مراجعة وحدة ما بيعلّم الموديل شي
    counts = df[USER_COL].value_counts()
    active = counts[counts >= min_reviews_per_user].index
    df = df[df[USER_COL].isin(active)]
    print(f"  After keeping users with >= {min_reviews_per_user} reviews: {len(df):,}")

    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42)
        print(f"  Sampled down to: {len(df):,}")

    df = df.reset_index(drop=True)

    # ترميز الـ IDs إلى 0..N-1 (الموديل بده أرقام متسلسلة)
    user2idx = {int(u): i for i, u in enumerate(df[USER_COL].unique())}
    item2idx = {int(r): i for i, r in enumerate(df[ITEM_COL].unique())}

    user_ids = df[USER_COL].map(user2idx).to_numpy(dtype=np.int64)
    item_ids = df[ITEM_COL].map(item2idx).to_numpy(dtype=np.int64)
    ratings = df[RATING_COL].to_numpy(dtype=np.float32)

    print(f"\n  Users  : {len(user2idx):,}")
    print(f"  Recipes: {len(item2idx):,}")
    print(f"  Ratings: {len(ratings):,}  (mean {ratings.mean():.2f})")

    return user_ids, item_ids, ratings, user2idx, item2idx


def main():
    p = argparse.ArgumentParser(description="Train NeuMF on reviews.csv")
    p.add_argument("--reviews", default="../data/reviews.csv")
    p.add_argument("--outdir", default="../data")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--learning_rate", type=float, default=0.001)
    p.add_argument("--embedding_dim", type=int, default=32)
    p.add_argument("--min_reviews", type=int, default=3)
    p.add_argument("--sample", type=int, default=None,
                   help="عدد التقييمات للتجربة السريعة (فاضي = الكل)")
    args = p.parse_args()

    reviews_path = Path(args.reviews)
    if not reviews_path.exists():
        print(f"File not found: {reviews_path.resolve()}")
        sys.exit(1)

    user_ids, item_ids, ratings, user2idx, item2idx = load_reviews(
        reviews_path, args.min_reviews, args.sample
    )

    print("\nTraining NeuMF...")
    rec = NCFRecommender(
        num_users=len(user2idx),
        num_items=len(item2idx),
        embedding_dim=args.embedding_dim,
    )
    metrics = rec.train(
        user_ids, item_ids, ratings,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    model_path = outdir / "ncf_model_trained.pt"
    rec.save(model_path)

    # الترميز ضروري وقت الاستخدام: بدنا نحوّل AuthorId/RecipeId الحقيقي -> index
    enc_path = outdir / "ncf_encoders.json"
    with open(enc_path, "w") as f:
        json.dump({"user2idx": user2idx, "item2idx": item2idx}, f)

    print(f"\nDone.")
    print(f"  Baseline RMSE (always predict mean): {metrics['baseline_rmse']:.4f}")
    print(f"  NeuMF    RMSE                      : {metrics['val_rmse']:.4f}")
    print(f"  Improvement over baseline          : {metrics['improvement_pct']:.1f}%")
    print(f"  Model    -> {model_path}")
    print(f"  Encoders -> {enc_path}")

    # تجربة صغيرة تثبت إنو النتائج مختلفة لكل مستخدم
    some_users = list(range(min(3, len(user2idx))))
    some_items = list(range(min(3, len(item2idx))))
    print("\nSanity check (predicted ratings):")
    for u in some_users:
        preds = rec.predict_batch([u] * len(some_items), some_items)
        print(f"  user_idx {u}: " + ", ".join(f"{v:.2f}" for v in preds))


if __name__ == "__main__":
    main()