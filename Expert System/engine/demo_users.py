"""
demo_users.py — بطاقات تعريف لمستخدمي الداتا (للعرض أمام اللجنة)

المشكلة:
    reviews.csv فيه AuthorId ورقم بس. كيف تعرضي "مستخدم معروف"
    قدام اللجنة وأنتِ ما بتعرفي عنه شي؟

الجواب:
    تاريخ تقييماته بيرسم شخصيته الغذائية. منستخرج:
      - اسمه (AuthorName موجود بالداتا)
      - كم وصفة قيّم ومتوسط تقييمه
      - القيم الغذائية للوصفات اللي أعطاها 5 نجوم
      - مقارنتها بالمتوسط العام -> "بيفضّل البروتين العالي"
      - أفضل وصفاته

الاستخدام:
    python demo_users.py --build --top 8
        يبني ملف demo_users.json فيه أنشط 8 مستخدمين

    python demo_users.py --show 1533
        يعرض بطاقة مستخدم معيّن
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NUTRIENTS = {
    "Calories": "السعرات",
    "ProteinContent": "البروتين",
    "FiberContent": "الألياف",
    "SugarContent": "السكر",
    "SodiumContent": "الصوديوم",
    "FatContent": "الدهون",
    "CarbohydrateContent": "الكربوهيدرات",
}


def build(reviews_path, recipes_path, out_path, top_n=8,
          min_ratings=30, min_std=0.7):
    print("Reading reviews...")
    rv = pd.read_csv(reviews_path,
                     usecols=["AuthorId", "AuthorName", "RecipeId", "Rating"])
    rv = rv.dropna(subset=["AuthorId", "RecipeId", "Rating"])
    rv = rv[rv["Rating"] > 0]
    print(f"  {len(rv):,} ratings")

    print("Reading recipes...")
    cols = ["RecipeId", "Name"] + list(NUTRIENTS)
    rc = pd.read_csv(recipes_path, low_memory=False)
    rc = rc[[c for c in cols if c in rc.columns]]
    print(f"  {len(rc):,} recipes")

    # المتوسط العام لكل عنصر — نقارن فيه تفضيلات المستخدم
    global_mean = {c: float(pd.to_numeric(rc[c], errors="coerce").mean())
                   for c in NUTRIENTS if c in rc.columns}

    # مو أنشط المستخدمين — أكترهم تمييزاً.
    # مستخدم بيعطي 97% خمس نجوم ما بيفرّق بين الوصفات، فتفضيلاته
    # بتطلع عادات أكل مش أذواق. منختار اللي عندهم تنوّع بالتقييم.
    g = rv.groupby("AuthorId")["Rating"]
    stats = pd.DataFrame({"n": g.size(), "std": g.std()}).fillna(0)
    stats = stats[(stats["n"] >= min_ratings) & (stats["std"] >= min_std)]
    if len(stats) == 0:
        print(f"ما في مستخدم عنده {min_ratings} تقييم مع تنوّع >= {min_std}")
        print("جرّبي --min_std 0.4")
        return
    # نرتّب بمزيج: تمييز عالي + نشاط كافٍ
    stats["score"] = stats["std"] * np.log1p(stats["n"])
    picked = stats.nlargest(top_n, "score").index.tolist()
    print(f"  اخترنا {len(picked)} مستخدم مميِّز "
          f"(متوسط تنوّع {stats.loc[picked, 'std'].mean():.2f})")
    print(f"\nBuilding cards for {len(picked)} users...")

    merged = rv[rv["AuthorId"].isin(picked)].merge(rc, on="RecipeId", how="left")

    cards = {}
    for aid in picked:
        sub = merged[merged["AuthorId"] == aid]
        sub = sub[sub["Name"].notna()]      # وصفات انحذفت وقت التنظيف
        if len(sub) < 5:
            continue
        liked = sub[sub["Rating"] >= 4.5]
        disliked = sub[sub["Rating"] <= 3]
        if len(liked) < 3:
            liked = sub[sub["Rating"] >= 4]

        prefs = []
        for col, ar in NUTRIENTS.items():
            if col not in sub.columns or col not in global_mean:
                continue
            v = pd.to_numeric(liked[col], errors="coerce").mean()
            # لو عنده وصفات ما حبّها، منقارن فيها — تباين أوضح
            g = (pd.to_numeric(disliked[col], errors="coerce").mean()
                 if len(disliked) >= 3 else global_mean[col])
            if not np.isfinite(g):
                g = global_mean[col]
            if not np.isfinite(v) or not g:
                continue
            diff = (v - g) / g * 100
            if abs(diff) >= 15:
                prefs.append({
                    "nutrient": ar,
                    "pct": round(float(diff), 1),
                    "user_avg": round(float(v), 1),
                    "global_avg": round(float(g), 1),
                })
        prefs.sort(key=lambda d: -abs(d["pct"]))

        top_recipes = (liked.sort_values("Rating", ascending=False)
                       .drop_duplicates("RecipeId").head(5))

        name = sub["AuthorName"].dropna()
        cards[str(int(aid))] = {
            "author_id": int(aid),
            "name": str(name.iloc[0]) if len(name) else f"User {int(aid)}",
            "n_ratings": int(len(sub)),
            "avg_rating": round(float(sub["Rating"].mean()), 2),
            "pct_five_star": round(float((sub["Rating"] >= 5).mean() * 100), 1),
            "n_disliked": int(len(disliked)),
            "rating_std": round(float(sub["Rating"].std()), 2),
            "preferences": prefs[:4],
            "top_recipes": [
                {"recipe_id": int(r["RecipeId"]),
                 "name": str(r.get("Name", "")),
                 "rating": float(r["Rating"])}
                for _, r in top_recipes.iterrows()
            ],
        }

    Path(out_path).write_text(
        json.dumps(cards, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")

    for aid in list(cards)[:3]:
        print()
        print_card(cards[aid])


def print_card(c):
    print("=" * 58)
    print(f"  {c['name']}   (AuthorId = {c['author_id']})")
    print("=" * 58)
    print(f"  عدد التقييمات : {c['n_ratings']}")
    print(f"  متوسط تقييمه  : {c['avg_rating']} / 5")
    print(f"  نسبة الخمس نجوم: {c['pct_five_star']}%")
    print(f"  تنوّع التقييم  : {c.get('rating_std', 0)}  "
          f"(قيّم {c.get('n_disliked', 0)} وصفة بـ 3 أو أقل)")

    if c["preferences"]:
        print()
        print("  يفضّل (مقارنةً بالوصفات اللي ما حبّها):")
        for p in c["preferences"]:
            arrow = "أعلى" if p["pct"] > 0 else "أقل"
            print(f"    - {p['nutrient']}: {abs(p['pct']):.0f}% {arrow} "
                  f"({p['user_avg']} مقابل {p['global_avg']})")

    if c["top_recipes"]:
        print()
        print("  من وصفاته المفضّلة:")
        for r in c["top_recipes"][:3]:
            print(f"    - {r['name'][:45]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews", default="../data/reviews.csv")
    ap.add_argument("--recipes", default="../data/cleaned_recipes.csv")
    ap.add_argument("--out", default="../data/demo_users.json")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--show", type=int, default=None)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--min_ratings", type=int, default=30)
    ap.add_argument("--min_std", type=float, default=0.7,
                    help="أقل تنوّع بالتقييم — الأعلى = تمييز أوضح")
    args = ap.parse_args()

    if args.build:
        build(args.reviews, args.recipes, args.out, args.top,
              args.min_ratings, args.min_std)
    elif args.show is not None:
        p = Path(args.out)
        if not p.exists():
            print("شغّلي --build أول")
            sys.exit(1)
        cards = json.loads(p.read_text(encoding="utf-8"))
        c = cards.get(str(args.show))
        if not c:
            print(f"AuthorId {args.show} مو بالملف. المتاح: {list(cards)}")
            sys.exit(1)
        print_card(c)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()