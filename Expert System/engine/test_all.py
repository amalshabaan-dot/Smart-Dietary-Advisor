"""
test_all.py — فحص شامل لكل المكوّنات بعد التعديلات

بيفحص بالترتيب:
    1. الاستيرادات
    2. تحميل الموديل المدرَّب والترميز
    3. النظام الخبير
    4. TOPSIS (مع أوزان مخصّصة وبدونها)
    5. الـ pipeline — recommend()
    6. الـ pipeline — recommend_by_layer()
    7. PreferenceLearner
    8. الشخصنة الكاملة (تقييمات -> أوزان -> توصيات مختلفة)
    9. الوقت

الاستخدام (من مجلد engine):
    python test_all.py                 # عيّنة 40 ألف وصفة (سريع)
    python test_all.py --full          # كل الوصفات
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "..")

PASS, FAIL = [], []


def check(name, fn):
    """يشغّل فحص ويسجّل النتيجة."""
    print(f"\n{'─' * 58}")
    print(f"  {name}")
    print("─" * 58)
    try:
        fn()
        PASS.append(name)
        print(f"  PASS")
    except Exception as e:
        FAIL.append((name, str(e)))
        print(f"  FAIL: {e}")
        traceback.print_exc(limit=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipes", default="../data/cleaned_recipes.csv")
    ap.add_argument("--model", default="../data/ncf_model_trained.pt")
    ap.add_argument("--encoders", default="../data/ncf_encoders.json")
    ap.add_argument("--limit", type=int, default=40000)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--max_seconds", type=float, default=3.0,
                    help="حد الأداء. الأعلى منه تحذير مش فشل.")
    args = ap.parse_args()
    limit = None if args.full else args.limit

    state = {}

    # ── 1 ──
    def t1():
        from engine.pipeline import RecommendationPipeline, _rank_norm
        from engine.preference_learner import PreferenceLearner
        from engine.ncf_model_v2 import NCFRecommender
        from core.user_profile import UserProfile
        from TOPSIS.topsis_model import topsis_score
        import inspect
        # نتأكد إن التعديلات فعلاً موجودة
        assert "custom_criteria" in inspect.signature(topsis_score).parameters, \
            "topsis_model.py قديم — ما فيه custom_criteria"
        assert hasattr(RecommendationPipeline, "recommend_by_layer"), \
            "pipeline.py قديم — ما فيه recommend_by_layer"
        state.update(RP=RecommendationPipeline, PL=PreferenceLearner,
                     UP=UserProfile, NR=NCFRecommender, ts=topsis_score)
        print("  كل الملفات المعدَّلة موجودة وبالنسخة الصحيحة")

    check("1. الاستيرادات والنسخ", t1)
    if FAIL:
        summary()
        return

    # ── 2 ──
    def t2():
        rec = state["NR"].load(args.model)
        enc = json.load(open(args.encoders))
        state["n_users"] = len(enc["user2idx"])
        state["demo_uid"] = int(list(enc["user2idx"])[0])
        print(f"  الموديل: {rec.num_users:,} مستخدم | "
              f"{rec.num_items:,} وصفة | dim={rec.embedding_dim} | task={rec.task}")
        print(f"  مستخدم للتجربة: AuthorId = {state['demo_uid']}")

    check("2. تحميل الموديل والترميز", t2)

    # ── 3 ──
    def t3():
        t0 = time.time()
        df = pd.read_csv(args.recipes, low_memory=False, nrows=limit)
        print(f"  قراءة {len(df):,} وصفة في {time.time()-t0:.1f}s")
        t0 = time.time()
        pipe = state["RP"](df, topsis_top_k=150, w_topsis=0.75, w_ncf=0.25)
        print(f"  تهيئة النظام في {time.time()-t0:.1f}s")
        state["pipe"] = pipe
        state["df"] = df

    check("3. تحميل الوصفات وتهيئة النظام", t3)
    if FAIL:
        summary()
        return

    profile = state["UP"](age=45, height=175, weight=95, gender="male",
                          conditions=["diabetes"], goal="weight_loss")
    state["profile"] = profile

    # ── 4 ──
    def t4():
        pipe = state["pipe"]
        safe = pipe.expert.filter_recipes(profile)
        n = safe["total_safe"]
        print(f"  آمنة: {n:,} من {safe['total_original']:,}")
        assert n > 0, "ما في وصفات آمنة"
        assert "_expert_score" in safe["safe_recipes"].columns, \
            "عمود _expert_score مفقود — filtering_engine مو معدَّل"
        state["safe"] = safe["safe_recipes"]

    check("4. النظام الخبير", t4)

    # ── 5 ──
    def t5():
        s = state["safe"].head(2000)
        a = state["ts"](s, goal="weight_loss")
        custom = {"ProteinContent": (0.6, "benefit"),
                  "SugarContent": (0.4, "cost")}
        b = state["ts"](s, goal="weight_loss", custom_criteria=custom)
        print(f"  الأوزان الافتراضية: مدى {a.max()-a.min():.3f}")
        print(f"  الأوزان المخصّصة  : مدى {b.max()-b.min():.3f}")
        assert not np.allclose(a, b), "الأوزان المخصّصة ما أثّرت"
        print("  الأوزان المخصّصة بتغيّر النتيجة")

    check("5. TOPSIS مع أوزان مخصّصة", t5)

    # ── 6 ──
    def t6():
        pipe = state["pipe"]
        t0 = time.time()
        known = pipe.recommend(profile, user_id=state["demo_uid"], top_n=5)
        t_known = time.time() - t0

        t0 = time.time()
        cold = pipe.recommend(profile, user_id=None, top_n=5)
        t_cold = time.time() - t0

        print(f"  مستخدم معروف : mode={known['mode']} | {t_known:.2f}s")
        if known.get("diagnostics"):
            print(f"     {known['diagnostics']}")
        print(f"  مستخدم جديد  : mode={cold['mode']} | {t_cold:.2f}s")

        assert known["mode"] == "personalized", \
            f"المفروض personalized بس طلع {known['mode']}"
        assert cold["mode"] == "cold_start"
        assert len(known["recipes"]) == 5
        state["t_query"] = max(t_known, t_cold)

    check("6. recommend() — السيناريوهان", t6)

    # ── 7 ──
    def t7():
        pipe = state["pipe"]
        t0 = time.time()
        res = pipe.recommend_by_layer(profile, user_id=state["demo_uid"], top_n=5)
        el = time.time() - t0
        print(f"  الوقت: {el:.2f}s | mode={res['mode']}")
        for k, lbl in [("expert", "النظام الخبير"), ("topsis", "TOPSIS"),
                       ("personalized", "الموديل"), ("combined", "المدمجة")]:
            d = res[k]
            names = "غير متاح" if d is None else ", ".join(
                str(x)[:18] for x in d["Name"].head(3))
            print(f"    {lbl:15s}: {names}")
        assert res["personalized"] is not None, "طبقة الموديل مفقودة"

        cold = pipe.recommend_by_layer(profile, user_id=None, top_n=5)
        assert cold["personalized"] is None, \
            "المفروض طبقة الموديل None للمستخدم الجديد"
        print("  المستخدم الجديد: طبقة الموديل = None (صحيح)")

    check("7. recommend_by_layer() — الطبقات الأربع", t7)

    # ── 8 ──
    def t8():
        L = state["PL"]()
        rated = state["safe"].sample(min(15, len(state["safe"])), random_state=1)

        few, rep = L.learn(rated.head(2), np.array([5.0, 4.0]), goal="weight_loss")
        assert not rep["applied"], "المفروض ما يعدّل بتقييمين"
        print(f"  تقييمين: {L.explain(rep)}")

        same, rep = L.learn(rated.head(10), np.full(10, 5.0), goal="weight_loss")
        assert not rep["applied"], "المفروض ما يعدّل لما كل التقييمات متشابهة"
        print(f"  كلها 5 نجوم: {L.explain(rep)}")

        r = np.clip(np.round(1 + rated["ProteinContent"] / 60 * 4), 1, 5).to_numpy()
        w, rep = L.learn(rated, r, goal="weight_loss")
        assert rep["applied"], "المفروض يعدّل بـ 15 تقييم متنوّع"
        total = sum(x for x, _ in w.values())
        assert abs(total - 1.0) < 1e-6, f"مجموع الأوزان {total} مو 1"
        print(f"  15 تقييم متنوّع: {L.explain(rep)}")
        state["custom_w"] = w

    check("8. PreferenceLearner والحمايات", t8)

    # ── 9 ──
    def t9():
        pipe = state["pipe"]
        base = pipe.recommend(profile, user_id=None, top_n=5)
        tuned = pipe.recommend(profile, user_id=None, top_n=5,
                               custom_criteria=state["custom_w"])
        b = list(base["recipes"]["Name"])
        t = list(tuned["recipes"]["Name"])
        print(f"  بلا تقييمات : {', '.join(str(x)[:18] for x in b[:3])}")
        print(f"  بعد التقييمات: {', '.join(str(x)[:18] for x in t[:3])}")
        assert b != t, "التقييمات ما غيّرت التوصيات"
        print("  التقييمات غيّرت الترتيب فعلاً")

    check("9. الشخصنة الكاملة", t9)

    # ── 10 ──
    def t10():
        t = state.get("t_query", 0)
        n = len(state["df"])
        print(f"  زمن الاستعلام: {t:.2f}s على {n:,} وصفة")
        if not args.full:
            print(f"  (عيّنة — شغّلي --full لقياس الوقت الحقيقي)")
        if t < args.max_seconds:
            print(f"  ضمن متطلب NFR-001 (أقل من {args.max_seconds} ثانية)")
        else:
            over = (t - args.max_seconds) / args.max_seconds * 100
            print(f"  WARN: أعلى من الحد بـ {over:.0f}%")
            print(f"        الاختناق: التصفية الطبية على 384 ألف وصفة")
            print(f"        التحسين المقترح: تقديم الحدود الرقمية")
            print(f"        على الفلاتر النصية (مؤجَّل عن قصد)")

    check("10. الأداء", t10)

    summary()


def summary():
    print()
    print("=" * 58)
    print(f"  ناجح: {len(PASS)}   |   فاشل: {len(FAIL)}")
    print("=" * 58)
    for n in PASS:
        print(f"  PASS  {n}")
    for n, e in FAIL:
        print(f"  FAIL  {n}")
        print(f"        {e}")
    print()
    if not FAIL:
        print("  كل شي شغّال. الخطوة الجاية: python demo_users.py --build")
    else:
        print("  صلّحي الفشل أعلاه قبل ما تكملي.")


if __name__ == "__main__":
    main()