"""
run_pipeline.py — تشغيل النظام الكامل

الاستخدام (من مجلد engine):
    python run_pipeline.py

خيارات:
    python run_pipeline.py --recipes "../data/cleaned_recipes.csv" --top 10
    python run_pipeline.py --user 1533          # مستخدم معيّن
    python run_pipeline.py --limit 50000        # جزء من الوصفات (أسرع للتجربة)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, "..")

from engine.pipeline import RecommendationPipeline   # noqa: E402
from core.user_profile import UserProfile            # noqa: E402


def pick_known_user(encoders_path):
    """يجيب أول AuthorId موجود بالموديل — حتى ما نخمّن رقم غلط."""
    p = Path(encoders_path)
    if not p.exists():
        return None
    enc = json.load(open(p))
    keys = list(enc.get("user2idx", {}).keys())
    return int(keys[0]) if keys else None


def show(title, res, top_n):
    print()
    print("=" * 62)
    print(title)
    print("=" * 62)
    print(f"mode  : {res['mode']}")
    print(f"stages: {res['stage_counts']}")
    if res.get("diagnostics"):
        print(f"diag  : {res['diagnostics']}")

    if len(res["recipes"]) == 0:
        print("ما في نتائج — القيود الطبية صارمة كتير لهالحالة")
        return

    cols = ["_rank", "Name", "Calories", "SugarContent",
            "SodiumContent", "ProteinContent", "_topsis_score"]
    if "_ncf_score" in res["recipes"].columns:
        cols.append("_ncf_score")
    cols.append("_final_score")
    cols = [c for c in cols if c in res["recipes"].columns]

    print()
    print(res["recipes"][cols].head(top_n).to_string(index=False))

    if res["warnings"]:
        print()
        print("تحذيرات:")
        for w in res["warnings"][:5]:
            print(f"  - {w}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipes", default="../data/cleaned_recipes.csv")
    ap.add_argument("--encoders", default="../data/ncf_encoders.json")
    ap.add_argument("--user", type=int, default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--topsis_k", type=int, default=150)
    ap.add_argument("--limit", type=int, default=None,
                    help="خُد أول N وصفة بس (للتجربة السريعة)")
    args = ap.parse_args()

    print("Loading recipes...")
    t0 = time.time()
    recipes = pd.read_csv(args.recipes, low_memory=False, nrows=args.limit)
    print(f"  {len(recipes):,} recipes in {time.time() - t0:.1f}s")

    pipe = RecommendationPipeline(recipes, topsis_top_k=args.topsis_k)

    # مريض سكري + ضغط، هدفه خسارة وزن
    profile = UserProfile(
        age=45,
        height=175,
        weight=95,
        gender="male",
        conditions=["diabetes"],
        goal="weight_loss",
    )

    user_id = args.user or pick_known_user(args.encoders)
    if user_id is None:
        print("\nما لقيت ncf_encoders.json — رح يشتغل cold_start بس")

    # ── السيناريو أ: مستخدم معروف ──
    t0 = time.time()
    res_known = pipe.recommend(profile, user_id=user_id, top_n=args.top)
    t_known = time.time() - t0
    show(f"السيناريو أ — مستخدم معروف (AuthorId={user_id})", res_known, args.top)
    print(f"\nالوقت: {t_known:.2f} ثانية")

    # ── السيناريو ب: مستخدم جديد ──
    t0 = time.time()
    res_new = pipe.recommend(profile, user_id=None, top_n=args.top)
    t_new = time.time() - t0
    show("السيناريو ب — مستخدم جديد (cold start)", res_new, args.top)
    print(f"\nالوقت: {t_new:.2f} ثانية")

    # ── الدليل: نفس المريض، مستخدمين مختلفين -> ترتيب مختلف ──
    if user_id is not None and res_known["mode"] == "personalized":
        enc = json.load(open(args.encoders))
        other_ids = [int(k) for k in list(enc["user2idx"].keys())[1:4]]

        print()
        print("=" * 62)
        print("الدليل على الشخصنة — نفس المريض، مستخدمين مختلفين")
        print("=" * 62)
        for uid in [user_id] + other_ids:
            r = pipe.recommend(profile, user_id=uid, top_n=5)
            names = ", ".join(str(x)[:22] for x in r["recipes"]["Name"])
            print(f"  AuthorId {uid:>8} -> {names}")


if __name__ == "__main__":
    main()