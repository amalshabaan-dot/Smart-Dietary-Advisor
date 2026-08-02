"""
train_ncf_implicit.py — تدريب NeuMF بصيغة الورقة الأصلية

الفرق عن train_ncf.py:
    train_ncf.py          : يتوقّع قيمة التقييم (4.2 من 5)
    train_ncf_implicit.py : يتوقّع احتمال التفاعل (0 أو 1)

ليش هالصيغة أفضل لداتاكم؟
    متوسط التقييمات 4.69 — تقريباً كل شي 5 نجوم. فالموديل بيتعلّم
    "هالمستخدم كريم بالتقييم" بدل "شو بيحب". و"كرم المستخدم" رقم
    ثابت بينحذف وقت الترتيب -> كل المستخدمين بياخدوا نفس النتائج.

    بالـ implicit feedback:
        المستخدم قيّم الوصفة  -> 1 (تفاعل)
        ما قيّمها              -> 0 (عيّنة عشوائية سلبية)

    كل المستخدمين عندهم نفس نسبة الإيجابي للسلبي، فما في "كرم"
    يتخبّى وراه. الموديل مجبور يتعلّم: شو بيميّز اختيارات هالمستخدم؟

    هاي صيغة He et al. 2017 الأصلية، ومقاييسها HR@10 و NDCG@10.

الاستخدام:
    python train_ncf_implicit.py --reviews "../data/reviews.csv" --epochs 5

✅ حالة حالية: هاد السكريبت أنتج data/ncf_model_implicit_full.pt —
   الموديل الافتراضي الحالي المستخدَم فعلياً بـ pipeline.py (منذ إصلاح
   critical_model_fix session)، مع تفاعل حقيقي أعلى بكثير من الموديل
   القديم (train_ncf.py). انظر PERSONALIZATION_PROOF.md للإثبات.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ncf_model_v2 import NCFRecommender

USER_COL = "AuthorId"
ITEM_COL = "RecipeId"
RATING_COL = "Rating"


def load_interactions(reviews_path, min_user=5, min_item=10, sample=None):
    """يقرا التفاعلات ويفلتر المستخدمين والوصفات النادرة."""
    print("Reading reviews...")
    df = pd.read_csv(reviews_path, usecols=[USER_COL, ITEM_COL, RATING_COL])
    print(f"  Total: {len(df):,}")

    df = df.dropna(subset=[USER_COL, ITEM_COL, RATING_COL])
    df = df[df[RATING_COL] > 0]
    df = df.drop_duplicates(subset=[USER_COL, ITEM_COL])
    print(f"  After cleaning: {len(df):,}")

    # الفلترة بالتناوب: حذف وصفات نادرة بيخلي مستخدمين نادرين والعكس
    for _ in range(3):
        ic = df[ITEM_COL].value_counts()
        df = df[df[ITEM_COL].isin(ic[ic >= min_item].index)]
        uc = df[USER_COL].value_counts()
        df = df[df[USER_COL].isin(uc[uc >= min_user].index)]

    print(f"  After filtering (user>={min_user}, item>={min_item}): {len(df):,}")

    if sample and sample < len(df):
        keep = df[USER_COL].drop_duplicates().sample(
            frac=min(1.0, sample / len(df)), random_state=42)
        df = df[df[USER_COL].isin(keep)]
        print(f"  Sampled: {len(df):,}")

    df = df.reset_index(drop=True)

    user2idx = {int(u): i for i, u in enumerate(df[USER_COL].unique())}
    item2idx = {int(r): i for i, r in enumerate(df[ITEM_COL].unique())}
    users = df[USER_COL].map(user2idx).to_numpy(np.int64)
    items = df[ITEM_COL].map(item2idx).to_numpy(np.int64)

    n_u, n_i = len(user2idx), len(item2idx)
    density = len(users) / (n_u * n_i) * 100
    print(f"\n  Users  : {n_u:,}")
    print(f"  Recipes: {n_i:,}")
    print(f"  Interactions: {len(users):,}")
    print(f"  Density: {density:.4f}%  "
          f"(avg {len(users)/n_i:.1f} reviews per recipe)")

    return users, items, user2idx, item2idx


def leave_one_out(users, items, n_items):
    """
    بروتوكول الورقة: نخبّي آخر تفاعل لكل مستخدم للاختبار.
    منقيّم: هل الموديل بيرجّع الوصفة المخبّاة ضمن أفضل 10
    من بين 100 (وحدة حقيقية + 99 عشوائية)؟
    """
    order = np.lexsort((np.arange(len(users)), users))
    users, items = users[order], items[order]

    last = np.zeros(len(users), bool)
    _, starts = np.unique(users, return_index=True)
    ends = np.append(starts[1:], len(users)) - 1
    last[ends] = True

    return users[~last], items[~last], users[last], items[last]


def evaluate(rec, test_users, test_items, user_pos, n_items, k=10, n_neg=99):
    """HR@k و NDCG@k — نفس مقاييس الورقة."""
    rng = np.random.RandomState(0)
    hits, ndcgs = [], []

    for u, pos in zip(test_users, test_items):
        seen = user_pos[u]
        negs = []
        while len(negs) < n_neg:
            c = rng.randint(0, n_items, n_neg * 2)
            c = c[~np.isin(c, list(seen))]
            negs.extend(c[: n_neg - len(negs)].tolist())

        cand = np.array([pos] + negs, dtype=np.int64)
        scores = rec.predict_batch(np.full(len(cand), u), cand)

        rank = int((scores > scores[0]).sum())   # ترتيب الوصفة الحقيقية
        if rank < k:
            hits.append(1.0)
            ndcgs.append(1.0 / np.log2(rank + 2))
        else:
            hits.append(0.0)
            ndcgs.append(0.0)

    return float(np.mean(hits)), float(np.mean(ndcgs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews", default="../data/reviews.csv")
    ap.add_argument("--outdir", default="../data")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--learning_rate", type=float, default=0.001)
    ap.add_argument("--embedding_dim", type=int, default=32)
    ap.add_argument("--negatives", type=int, default=4,
                    help="عدد السلبيات لكل إيجابي")
    ap.add_argument("--min_user", type=int, default=5)
    ap.add_argument("--min_item", type=int, default=10)
    ap.add_argument("--eval_users", type=int, default=1500)
    ap.add_argument("--patience", type=int, default=5)
    args = ap.parse_args()

    path = Path(args.reviews)
    if not path.exists():
        print(f"File not found: {path.resolve()}")
        sys.exit(1)

    users, items, user2idx, item2idx = load_interactions(
        path, args.min_user, args.min_item)
    n_items = len(item2idx)

    tr_u, tr_i, te_u, te_i = leave_one_out(users, items, n_items)
    print(f"\n  Train: {len(tr_u):,} | Test (leave-one-out): {len(te_u):,}")

    # الوصفات اللي تفاعل معها كل مستخدم — لتجنّب اختيارها كسلبيات
    user_pos = {}
    for u, i in zip(users, items):
        user_pos.setdefault(u, set()).add(i)

    # ── بناء عيّنات سلبية ──
    print(f"\nSampling {args.negatives} negatives per positive...")
    rng = np.random.RandomState(42)
    n_pos = len(tr_u)
    neg_u = np.repeat(tr_u, args.negatives)
    neg_i = rng.randint(0, n_items, n_pos * args.negatives)

    # نصلّح السلبيات اللي طلعت إيجابية فعلاً
    for _ in range(3):
        bad = np.array([it in user_pos[us] for us, it in zip(neg_u, neg_i)])
        if not bad.any():
            break
        neg_i[bad] = rng.randint(0, n_items, bad.sum())

    all_u = np.concatenate([tr_u, neg_u])
    all_i = np.concatenate([tr_i, neg_i])
    labels = np.concatenate([np.ones(n_pos, np.float32),
                             np.zeros(len(neg_u), np.float32)])
    print(f"  Training rows: {len(all_u):,} "
          f"({n_pos:,} positive + {len(neg_u):,} negative)")

    # ── التدريب ──
    print("\nTraining NeuMF (implicit feedback)...")
    rec = NCFRecommender(len(user2idx), n_items,
                         embedding_dim=args.embedding_dim, task="implicit")
    t0 = time.time()
    rec.train(all_u, all_i, labels,
              epochs=args.epochs, batch_size=args.batch_size,
              learning_rate=args.learning_rate, patience=args.patience)
    print(f"  Training time: {time.time() - t0:.0f}s")

    # ── التقييم بمقاييس الورقة ──
    print("\nEvaluating (HR@10, NDCG@10)...")
    n_eval = min(args.eval_users, len(te_u))
    sel = np.random.RandomState(0).choice(len(te_u), n_eval, replace=False)
    hr, ndcg = evaluate(rec, te_u[sel], te_i[sel], user_pos, n_items)

    print(f"\n  HR@10   : {hr:.4f}   (عشوائي = 0.10)")
    print(f"  NDCG@10 : {ndcg:.4f}   (عشوائي = 0.045)")
    print(f"  التحسّن عن العشوائي: {hr / 0.10:.1f}x")

    # ── الحفظ ──
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    rec.save(out / "ncf_model_trained.pt")
    json.dump({"user2idx": user2idx, "item2idx": item2idx},
              open(out / "ncf_encoders.json", "w"))
    print(f"\n  Model    -> {out / 'ncf_model_trained.pt'}")
    print(f"  Encoders -> {out / 'ncf_encoders.json'}")
    print("\nشغّلي diagnose_ncf.py لتشوفي نسبة التفاعل.")


if __name__ == "__main__":
    main()