"""
test_ncf_model.py - اختبار سريع بدون بيانات حقيقية

الاستخدام:
    python test_ncf_model.py

الهدف: نتأكد إنو الموديل بيتعلم تفضيلات مختلفة لكل مستخدم.
"""

import numpy as np
from ncf_model_v2 import NCFRecommender


def main():
    np.random.seed(1)

    # بيانات مصطنعة فيها نمط واضح:
    # 3 أذواق. كل مستخدم بحب نوع واحد من الوصفات.
    n_users, n_items = 200, 300
    rows = []
    for u in range(n_users):
        taste = u % 3
        for _ in range(60):
            i = np.random.randint(n_items)
            r = 5.0 if (i % 3) == taste else 1.5
            rows.append((u, i, r + np.random.randn() * 0.3))

    users, items, ratings = map(np.array, zip(*rows))

    print("Training on synthetic data with a known pattern...")
    rec = NCFRecommender(n_users, n_items, embedding_dim=16)
    metrics = rec.train(users, items, ratings, epochs=12, batch_size=256)

    print(f"\nValidation RMSE: {metrics['val_rmse']:.4f}")

    print("\nنفس الوصفات، مستخدمين مختلفين:")
    print("(كل مستخدم لازم يعطي ~5 لنوعه المفضّل و~1.5 للباقي)\n")
    test_items = [0, 1, 2]   # النوع 0، 1، 2
    ok = True
    for uid in range(3):
        preds = rec.predict_batch([uid] * 3, test_items)
        line = ", ".join(f"{v:.2f}" for v in preds)
        print(f"  user {uid} (يحب النوع {uid % 3}) -> [{line}]")
        if np.argmax(preds) != uid % 3:
            ok = False

    print()
    if ok:
        print("PASS - الموديل تعلّم التفضيلات الشخصية صح")
    else:
        print("FAIL - الموديل ما تعلّم النمط (جرّبي epochs أكتر)")

    # اختبار الحفظ والتحميل
    rec.save("_tmp_test_model.pt")
    rec2 = NCFRecommender.load("_tmp_test_model.pt")
    same = np.allclose(rec.predict_batch([0, 1], [0, 1]),
                       rec2.predict_batch([0, 1], [0, 1]))
    print("PASS - save/load" if same else "FAIL - save/load")

    import os
    os.remove("_tmp_test_model.pt")


if __name__ == "__main__":
    main()
