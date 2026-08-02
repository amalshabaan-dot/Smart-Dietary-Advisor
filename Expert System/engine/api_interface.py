"""
api_interface.py — Production Entry Point for External Callers (e.g. Django)
=============================================================================
هاي نقطة الدخول الحقيقية للاستخدام الخارجي (Django backend أو أي مستدعي
آخر) — بديل نظيف عن التعامل المباشر مع RecommendationPipeline/UserProfile/
TOPSIS/NCF/TasteProfile. المستدعي بس بيبعت قيم بايثون عادية (dict-shaped
kwargs) وبيرجعله dict فيه ثلاث قوائم recipes.

⚠️ الملفات دي مش نقطة الدخول الحقيقية (legacy/demo، شوفي التعليق أعلى كل
   ملف منها):
       Expert System/main.py
       TOPSIS/main.py
       TOPSIS/run_topsis.py

الاستخدام من Django (مثال):

    from engine.api_interface import get_recommendations

    def recommend_view(request):
        result = get_recommendations(
            age=45, height=175, weight=95, gender="male",
            conditions=["diabetes"], goal="weight_loss",
            user_id=request.user.id,
        )
        # result["expert_system"], result["topsis"], result["recommendations"]
        # كل وحدة منهم list[dict] — جاهزة مباشرة لـ JsonResponse(result).
        return JsonResponse(result)

    # مستخدم جديد بدون تاريخ تقييمات (cold start) — بس عندو تفضيل نصي:
    result = get_recommendations(
        age=28, height=165, weight=60, gender="female",
        goal="weight_loss", user_id=new_user.id,
        taste_preference_text="I love spicy Mexican food",
    )

التحميل مرة وحدة فقط:
    أول استدعاء لـ get_recommendations() (أو init() الصريحة) بيحمّل بيانات
    الوصفات كاملة (384,541) + موديل NCF + كاش TasteProfile — قياس فعلي:
    ~38 ثانية. الاستدعاءات اللي بعدها بتستخدم نفس النسخة المحمَّلة بالذاكرة
    (module-level singleton)، فبتكون سريعة. لا حاجة لاستدعاء init() يدوياً —
    بس متوفّرة لو Django حاب يسخّن الكاش وقت إقلاع السيرفر (AppConfig.ready())
    بدل أول طلب حقيقي.

    ⚠️ ملاحظة صراحة: الـ singleton هون بسيط بدون قفل (threading.Lock). لو
    عندك عدة threads بنفس الـ process ممكن يطلبوا get_recommendations() في
    نفس اللحظة الأولى قبل ما يخلص التحميل، ممكن يصير تحميل مكرر (مو خطأ
    منطقي، بس هدر وقت). إذا الـ deployment عندك multi-threaded-per-process
    فعلاً، قوليلي نضيف قفل.
"""

import json
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

_HERE = Path(__file__).resolve()
_EXPERT_ROOT = _HERE.parent.parent          # .../Expert System
_PROJECT_ROOT = _EXPERT_ROOT.parent          # .../Smart-Dietary-Advisor

for _p in (str(_EXPERT_ROOT), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from engine.pipeline import RecommendationPipeline   # noqa: E402
from core.user_profile import UserProfile            # noqa: E402

RECIPES_PATH = _EXPERT_ROOT / "data" / "cleaned_recipes.csv"

_pipeline: Optional[RecommendationPipeline] = None


def _get_pipeline() -> RecommendationPipeline:
    """يحمّل RecommendationPipeline مرة وحدة (singleton على مستوى الموديول)."""
    global _pipeline
    if _pipeline is None:
        recipes = pd.read_csv(RECIPES_PATH, low_memory=False)
        _pipeline = RecommendationPipeline(recipes)
    return _pipeline


def init() -> None:
    """
    تحميل صريح واختياري — لو حبيتي تسخّني الكاش وقت إقلاع السيرفر
    (مثلاً Django AppConfig.ready()) بدل أول طلب حقيقي. غير إجبارية:
    get_recommendations() بتستدعيها تلقائياً لو ما صارت.
    """
    _get_pipeline()


def _df_to_records(df: pd.DataFrame) -> List[dict]:
    """
    تحويل DataFrame لقائمة dict بايثون عادية (JSON-safe) — بدون numpy
    dtypes ولا NaN، بلا أي كلاس مخصّص يحتاج المستدعي يستورده.
    """
    if df is None or len(df) == 0:
        return []
    return json.loads(df.to_json(orient="records"))


def get_recommendations(
    age: int,
    height: float,
    weight: float,
    gender: str,
    conditions: Optional[List[str]] = None,
    allergies: Optional[List[str]] = None,
    preferences: Optional[List[str]] = None,
    goal: Optional[str] = None,
    activity_level: str = "light",
    meal_type: str = "any",
    pregnant: bool = False,
    user_id: Optional[int] = None,
    taste_preference_text: Optional[str] = None,
    expert_n: int = 500,
    topsis_n: int = 500,
    final_n: int = 30,
) -> dict:
    """
    نقطة الدخول العامة الوحيدة للاستخدام الخارجي.

    المدخلات كلها أنواع بايثون عادية (dict/str/int/float/bool/list) —
    المستدعي ما بيحتاج يستورد UserProfile ولا RecommendationPipeline ولا
    أي كلاس من هالمشروع.

    user_id:
        معرّف المستخدم بتطبيقك أنت (مثلاً request.user.id بـ Django) —
        مو بالضرورة موجود بتدريب NCF (reviews.csv الأصلي لـ Food.com).
        لو موجود هناك -> شخصنة NCF. لو مش موجود -> "مستخدم جديد" تلقائياً.

    taste_preference_text:
        نص حر اختياري (مثلاً "I love spicy Mexican food") — يُستخدم فقط
        لو معطى، وبيسجَّل عبر TasteProfile.register(user_id, ...) قبل
        التوصية. مفيد تحديداً للمستخدم الجديد (cold start) اللي مالوش
        تاريخ تقييمات — طبقة شخصنة بديلة لما NCF ما بينفع.

    يرجّع dict:
        {
            "expert_system":   list[dict],   # أفضل expert_n (نظام خبير)
            "topsis":          list[dict],   # أفضل topsis_n (TOPSIS)
            "recommendations": list[dict],   # أفضل final_n (النهائية المدمجة)
            "mode":            str,          # "personalized" | "cold_start" | "no_results"
            "diagnostics":     dict,
            "warnings":        list[str],
        }
    """
    profile = UserProfile(
        age=age, height=height, weight=weight, gender=gender,
        pregnant=pregnant,
        conditions=conditions or [],
        allergies=allergies or [],
        preferences=preferences or [],
        goal=goal,
        activity_level=activity_level,
        meal_type=meal_type,
    )

    pipeline = _get_pipeline()

    if taste_preference_text and user_id is not None:
        pipeline.taste.register(user_id, taste_preference_text)

    result = pipeline.recommend_three_tier(
        profile, user_id=user_id,
        expert_n=expert_n, topsis_n=topsis_n, final_n=final_n,
    )

    return {
        "expert_system": _df_to_records(result["expert_system"]),
        "topsis": _df_to_records(result["topsis"]),
        "recommendations": _df_to_records(result["recommendations"]),
        "mode": result["mode"],
        "diagnostics": result.get("diagnostics", {}),
        "warnings": result.get("warnings", []),
    }
