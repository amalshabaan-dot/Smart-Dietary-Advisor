"""
diagnose_ncf.py — هل الموديل تعلّم تفاعل حقيقي بين المستخدم والوصفة؟

السؤال:
    التقييم = شهرة الوصفة + كرم المستخدم + تفاعل
    أول جزئين ما بيفرّقوا بالترتيب. بدنا نعرف: الجزء الثالث موجود ولا لأ؟

الطريقة:
    ناخد مستخدمين ونخلّيهم يرتّبوا نفس مجموعة الوصفات.
    لو الترتيبين متطابقين (ارتباط ~1.0) -> ما في تفاعل.

الاستخدام (من مجلد engine):
    python diagnose_ncf.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "..")
from engine.ncf_model_v2 import NCFRecommender   # noqa: E402


def spearman(a, b):
    """معامل ارتباط الرتب — 1.0 يعني ترتيب متطابق تماماً."""
    ra = a.argsort().argsort().astype(float)
    rb = b.argsort().argsort().astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom else 1.0


def main():
    model_path = Path("../data/ncf_model_trained.pt")
    enc_path = Path("../data/ncf_encoders.json")

    if not model_path.exists():
        print(f"ما لقيت {model_path}")
        return

    rec = NCFRecommender.load(str(model_path))
    print(f"Model: {rec.num_users:,} users | {rec.num_items:,} recipes "
          f"| dim={rec.embedding_dim}\n")

    rng = np.random.RandomState(0)
    items = rng.choice(rec.num_items, size=300, replace=False)
    users = rng.choice(rec.num_users, size=25, replace=False)

    preds = np.vstack([
        rec.predict_batch(np.full(len(items), u), items) for u in users
    ])

    # ── 1) هل الترتيب متطابق بين المستخدمين؟ ──
    corrs = np.array([
        spearman(preds[i], preds[j])
        for i in range(len(users)) for j in range(i + 1, len(users))
    ])

    print("=" * 58)
    print("1. تطابق الترتيب بين المستخدمين (Spearman)")
    print("=" * 58)
    print(f"   المتوسط : {corrs.mean():.4f}")
    print(f"   الأدنى  : {corrs.min():.4f}")
    print()
    if corrs.mean() > 0.98:
        print("   >> كل المستخدمين بيرتّبوا الوصفات بنفس الترتيب تقريباً.")
        print("      الموديل ما تعلّم تفاعل — بس شهرة + إزاحة.")
        verdict = "no_interaction"
    elif corrs.mean() > 0.90:
        print("   >> تفاعل ضعيف. الشهرة لسا مسيطرة.")
        verdict = "weak"
    else:
        print("   >> في تفاعل حقيقي. الشخصنة ممكنة.")
        verdict = "ok"

    # ── 2) تفكيك مصادر التباين ──
    grand = preds.mean()
    item_effect = preds.mean(axis=0) - grand
    user_effect = preds.mean(axis=1) - grand
    interaction = preds - grand - item_effect[None, :] - user_effect[:, None]

    v_item = float(np.var(item_effect))
    v_user = float(np.var(user_effect))
    v_inter = float(np.var(interaction))
    total = max(v_item + v_user + v_inter, 1e-12)

    print()
    print("=" * 58)
    print("2. من وين جاي التباين بالتوقعات؟")
    print("=" * 58)
    print(f"   شهرة الوصفة  : {v_item / total * 100:5.1f}%")
    print(f"   كرم المستخدم : {v_user / total * 100:5.1f}%")
    print(f"   التفاعل      : {v_inter / total * 100:5.1f}%   <- هاد اللي بيشخصن")

    # ── 3) هل تمثيلات المستخدمين متنوّعة؟ ──
    w = rec.model.gmf_user.weight.detach().cpu().numpy()
    unit = w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-9)
    idx = rng.choice(rec.num_users, size=min(400, rec.num_users), replace=False)
    sample = unit[idx]
    cos = sample @ sample.T
    off = cos[~np.eye(len(sample), dtype=bool)]

    print()
    print("=" * 58)
    print("3. تنوّع تمثيلات المستخدمين (User Embeddings)")
    print("=" * 58)
    print(f"   متوسط التشابه بين المستخدمين: {off.mean():.4f}")
    print("   >> " + ("منهارة: كل المستخدمين تقريباً نفس المتجه."
                     if abs(off.mean()) > 0.8 else "متنوّعة."))

    # ── الخلاصة ──
    print()
    print("=" * 58)
    print("الخلاصة")
    print("=" * 58)
    if verdict == "ok":
        print("الموديل منيح. لو الترتيب لسا متشابه بالـ pipeline،")
        print("المشكلة بالدمج — ارفعي w_ncf أو topsis_k.")
    else:
        print("الموديل ما تعلّم تفاعل كافي. السبب المرجّح: الـ early stopping")
        print("وقف عند epoch 1، فما لحق يتعلّم غير الأنماط العامة.")
        print()
        print("جرّبي معدّل تعلّم أبطأ — بيتعلّم أطول قبل ما يبدأ يحفظ:")
        print()
        print('   python train_ncf.py --reviews "../data/reviews.csv" \\')
        print("       --learning_rate 0.0003 --epochs 25 --embedding_dim 32 \\")
        print("       --batch_size 1024")
        print()
        print("خُدي نسخة احتياطية أول:")
        print('   copy "..\\data\\ncf_model_trained.pt" "..\\data\\ncf_backup.pt"')
        print()
        print("بعد التدريب شغّلي هالملف مرة تانية وقارني نسبة التفاعل.")


if __name__ == "__main__":
    main()