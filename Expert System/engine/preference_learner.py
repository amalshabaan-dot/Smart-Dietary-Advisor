"""
preference_learner.py — تعلّم تفضيلات المستخدم من تقييماته

المشكلة اللي بيحلها:
    NeuMF مدرَّب على مستخدمي Food.com. جدول متجهاته ثابت الحجم.
    لما يسجّل مستخدم جديد بالتطبيق، ما إله مكان بالجدول — فتقييماته
    ما بتنفع إلا بإعادة تدريب كاملة.

    هالوحدة بتعطي شخصنة فورية بدون إعادة تدريب: بتقارن القيم الغذائية
    للوصفات اللي حبّها المستخدم مع اللي ما حبّها، وبتعدّل أوزان TOPSIS.

مثال:
    قيّم 5 وصفات عالية البروتين بـ 5 نجوم
    وقيّم 3 وصفات خفيفة بـ 2
    -> النظام يرفع وزن البروتين ويخفّض وزن السعرات

الحدود الطبية ما بتتأثر إطلاقاً. النظام الخبير بيبقى مطلق.
التفضيلات بتعدّل الترتيب بس، مو السلامة.

الاستخدام:
    learner = PreferenceLearner()
    weights = learner.learn(rated_recipes_df, ratings, goal="weight_loss")
    scores = topsis_score(candidates, goal="weight_loss", custom_weights=weights)
"""

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from TOPSIS.topsis_model import (   # noqa: E402
    CRITERIA, GOAL_CRITERIA, DEFAULT_CRITERIA,
)


class PreferenceLearner:
    """
    يتعلّم من (وصفات مقيّمة + تقييماتها) أي عناصر غذائية بيفضّلها المستخدم.

    المعاملات:
        min_ratings  : أقل عدد تقييمات قبل ما نبدأ نعدّل (تحت هيك = ضجيج)
        max_shift    : أقصى تغيير مسموح بالوزن (0.5 = ±50%)
        full_trust_at: عدد التقييمات اللي عنده منثق بالإشارة كاملة
    """

    def __init__(self, min_ratings: int = 3, max_shift: float = 0.5,
                 full_trust_at: int = 25):
        self.min_ratings = min_ratings
        self.max_shift = max_shift
        self.full_trust_at = full_trust_at

    # ──────────────────────────────────────────────────────
    def learn(
        self,
        rated_recipes: pd.DataFrame,
        ratings: np.ndarray,
        goal: Optional[str] = None,
    ) -> Tuple[Dict[str, Tuple[float, str]], Dict]:
        """
        يرجّع (الأوزان المعدَّلة، تقرير الشرح).

        rated_recipes : DataFrame فيه الأعمدة الغذائية للوصفات المقيَّمة
        ratings       : مصفوفة تقييمات 1-5 بنفس ترتيب الصفوف
        goal          : هدف المستخدم الغذائي
        """
        base = dict(GOAL_CRITERIA.get(goal, DEFAULT_CRITERIA))
        ratings = np.asarray(ratings, dtype=float)
        n = len(ratings)

        report = {"n_ratings": n, "applied": False, "shifts": {}}

        if n < self.min_ratings:
            report["reason"] = (f"عدد التقييمات {n} أقل من الحد الأدنى "
                                f"{self.min_ratings}")
            return base, report

        # لازم يكون في تنوّع بالتقييمات — لو كلها 5 ما في شي نتعلّمه
        if ratings.std() < 0.3:
            report["reason"] = "كل التقييمات متقاربة — ما في إشارة تفضيل"
            return base, report

        # الثقة بتكبر مع عدد التقييمات (تقليص Bayesian بسيط)
        trust = min(1.0, n / self.full_trust_at)

        # مركزة التقييمات: موجب = حبّها، سالب = ما حبّها
        centered = ratings - ratings.mean()

        adjusted = {}
        for col, (w, direction) in base.items():
            if col not in rated_recipes.columns:
                adjusted[col] = (w, direction)
                continue

            vals = pd.to_numeric(rated_recipes[col], errors="coerce").to_numpy()
            ok = ~np.isnan(vals)
            if ok.sum() < self.min_ratings or np.nanstd(vals[ok]) < 1e-9:
                adjusted[col] = (w, direction)
                continue

            # الارتباط بين قيمة العنصر والتقييم
            v = (vals[ok] - vals[ok].mean()) / (vals[ok].std() + 1e-9)
            c = centered[ok]
            corr = float((v * c).mean() / (c.std() + 1e-9))
            corr = float(np.clip(corr, -1.0, 1.0))

            # الاتجاه مهم: ارتباط موجب مع عنصر "cost" يعني المستخدم
            # بيحبه رغم إنه نظرياً سيّئ -> منخفّض وزنه بدل ما نرفعه
            signed = corr if direction == "benefit" else -corr

            shift = 1.0 + self.max_shift * signed * trust
            new_w = max(0.01, w * shift)
            adjusted[col] = (new_w, direction)

            if abs(shift - 1.0) > 0.05:
                report["shifts"][col] = {
                    "from": round(w, 3),
                    "to": round(new_w, 3),
                    "correlation": round(corr, 3),
                    "direction": direction,
                }

        # إعادة التطبيع حتى مجموع الأوزان = 1
        total = sum(w for w, _ in adjusted.values())
        adjusted = {k: (w / total, d) for k, (w, d) in adjusted.items()}

        report["applied"] = True
        report["trust"] = round(trust, 2)
        return adjusted, report

    # ──────────────────────────────────────────────────────
    @staticmethod
    def explain(report: Dict) -> str:
        """سطر عربي يشرح شو تغيّر — للعرض بالواجهة."""
        if not report.get("applied"):
            return f"لا تخصيص بعد ({report.get('reason', '')})"

        if not report["shifts"]:
            return "تقييماتك متوافقة مع الإعدادات الافتراضية"

        names = {
            "ProteinContent": "البروتين",
            "FiberContent": "الألياف",
            "Calories": "السعرات",
            "SugarContent": "السكر",
            "SodiumContent": "الصوديوم",
            "FatContent": "الدهون",
            "CarbohydrateContent": "الكربوهيدرات",
        }
        parts = []
        for col, s in sorted(report["shifts"].items(),
                             key=lambda kv: -abs(kv[1]["to"] - kv[1]["from"])):
            name = names.get(col, col)
            up = s["to"] > s["from"]
            if s.get("direction") == "benefit":
                parts.append(f"{'نركّز أكتر على' if up else 'خفّفنا التركيز على'} {name}")
            else:
                parts.append(f"{'نتجنّب' if up else 'صرنا أقل تشدّداً بـ'} {name} أكتر"
                             if up else f"صرنا أقل تشدّداً بـ {name}")
        return "بناءً على تقييماتك: " + "، ".join(parts[:3])