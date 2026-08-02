"""
profile_pipeline.py — وين بيروح الوقت؟

بيقيس كل مرحلة لحالها على الداتا الكاملة، وبيجرّب إعدادات
مختلفة لـ topsis_top_k و n_reference_users.

الاستخدام (من مجلد engine):
    python profile_pipeline.py
"""

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "..")

from engine.pipeline import RecommendationPipeline      # noqa: E402
from core.user_profile import UserProfile               # noqa: E402
from TOPSIS.topsis_model import topsis_score            # noqa: E402


def timed(label, fn, runs=3):
    """يشغّل الدالة عدة مرات ويرجّع أسرع زمن (أدق من المتوسط)."""
    out = None
    best = float("inf")
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    print(f"  {label:38s} {best*1000:8.0f} ms")
    return out, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipes", default="../data/cleaned_recipes.csv")
    ap.add_argument("--encoders", default="../data/ncf_encoders.json")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    print("Loading...")
    df = pd.read_csv(args.recipes, low_memory=False)
    print(f"  {len(df):,} recipes\n")

    pipe = RecommendationPipeline(df, topsis_top_k=150,
                                  w_topsis=0.75, w_ncf=0.25)
    uid = int(list(json.load(open(args.encoders))["user2idx"])[0])

    profile = UserProfile(age=45, height=175, weight=95, gender="male",
                          conditions=["diabetes"], goal="weight_loss")

    print("=" * 58)
    print("  زمن كل مرحلة")
    print("=" * 58)

    safe_out, t_expert = timed(
        "1. النظام الخبير (384K وصفة)",
        lambda: pipe.expert.filter_recipes(profile), args.runs)
    safe = safe_out["safe_recipes"]
    print(f"     -> {len(safe):,} وصفة آمنة")

    _, t_topsis = timed(
        f"2. TOPSIS ({len(safe):,} وصفة)",
        lambda: topsis_score(safe, goal=profile.goal), args.runs)

    safe2 = safe.copy()
    safe2["_topsis_score"] = topsis_score(safe2, goal=profile.goal)
    cand = safe2.nlargest(150, "_topsis_score").copy()

    rids = cand["RecipeId"].astype("int64").to_numpy()
    iidx = np.array([pipe.item2idx.get(int(r), -1) for r in rids])
    seen = iidx >= 0

    if pipe.ncf is not None:
        uidx = pipe.user2idx.get(uid, 0)
        _, t_pred = timed(
            "3. NeuMF توقّع (150 وصفة)",
            lambda: pipe.ncf.predict_batch(
                np.full(seen.sum(), uidx), iidx[seen]), args.runs)

        _, t_base = timed(
            f"4. خط الشهرة ({pipe.n_reference_users} مستخدم مرجعي)",
            lambda: pipe._item_baseline(iidx, seen), args.runs)
    else:
        t_pred = t_base = 0.0

    _, t_full = timed("الكامل: recommend()",
                      lambda: pipe.recommend(profile, user_id=uid, top_n=10),
                      args.runs)

    print()
    print("=" * 58)
    print("  التوزيع")
    print("=" * 58)
    parts = [("النظام الخبير", t_expert), ("TOPSIS", t_topsis),
             ("NeuMF توقّع", t_pred), ("خط الشهرة", t_base)]
    for name, t in parts:
        pct = t / t_full * 100 if t_full else 0
        bar = "#" * int(pct / 2.5)
        print(f"  {name:16s} {t*1000:7.0f} ms  {pct:5.1f}%  {bar}")

    print()
    print("=" * 58)
    print("  تأثير الإعدادات")
    print("=" * 58)

    for k in (50, 100, 150, 300):
        p = RecommendationPipeline(df, topsis_top_k=k,
                                   w_topsis=0.75, w_ncf=0.25)
        _, t = timed(f"topsis_top_k = {k}",
                     lambda: p.recommend(profile, user_id=uid, top_n=10), 2)

    for n in (50, 100, 200):
        p = RecommendationPipeline(df, topsis_top_k=150, n_reference_users=n,
                                   w_topsis=0.75, w_ncf=0.25)
        _, t = timed(f"n_reference_users = {n}",
                     lambda: p.recommend(profile, user_id=uid, top_n=10), 2)

    print()
    print("=" * 58)
    print("  الخلاصة")
    print("=" * 58)
    biggest = max(parts, key=lambda kv: kv[1])
    print(f"  أكبر مستهلك: {biggest[0]} ({biggest[1]*1000:.0f} ms)")
    if biggest[0] == "النظام الخبير":
        print("  -> التصفية الطبية على 384 ألف وصفة هي الاختناق.")
        print("     الحل: تخزين مؤقت حسب توليفة (الأمراض + الحساسيات + الهدف).")
        print("     المستخدمين اللي عندهم نفس الحالة بياخدوا نفس الوصفات الآمنة.")


if __name__ == "__main__":
    main()