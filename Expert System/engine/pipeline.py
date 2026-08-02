"""
pipeline.py — الربط الكامل بين الطبقات الثلاث

    UserProfile
        |
        v
    [1] Expert System   -> استبعاد كل وصفة خطرة طبياً (سلامة مطلقة)
        |                  384,541  ->  بضع مئات/آلاف
        v
    [2] TOPSIS          -> ترتيب متعدد المعايير حسب الهدف الغذائي
        |                  ->  أفضل K وصفة (افتراضي 500)
        v
    [3] NeuMF           -> توقّع تقييم المستخدم لكل وصفة من الـ K
        |                  (يشتغل فقط للمستخدم المعروف)
        v
    Final Score = 0.4 * TOPSIS + 0.6 * NeuMF
        |
        v
    أفضل N وصفة + سبب لكل وحدة

سيناريوهان:
    - مستخدم معروف (عنده تقييمات سابقة)  -> الثلاث طبقات
    - مستخدم جديد (cold start)            -> Expert + TOPSIS فقط،
                                             والـ mode بيرجع "cold_start"

الاستخدام:
    from pipeline import RecommendationPipeline

    pipe = RecommendationPipeline(recipes_df)
    result = pipe.recommend(profile, user_id=1533, top_n=10)
"""

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# نضيف جذر المشروع للمسار حتى نقدر نستورد TOPSIS
_HERE = Path(__file__).resolve()
_EXPERT_ROOT = _HERE.parent.parent          # .../Expert System
_PROJECT_ROOT = _EXPERT_ROOT.parent          # .../Smart-Dietary-Advisor

for _p in (str(_EXPERT_ROOT), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from engine.filtering_engine import DietaryExpertSystem   # noqa: E402
from TOPSIS.topsis_model import topsis_score              # noqa: E402



def _rank_norm(values: np.ndarray) -> np.ndarray:
    """
    يحوّل أي إشارة لنسبة مئوية داخل نفس المجموعة -> [0, 1].

    ليش؟ NeuMF بيتوقع تقييمات بمدى ضيّق (مثلاً 4.3-4.5) بينما TOPSIS
    مداها الطبيعي أوسع. لو جمعناهم كما هم، الإشارة الأوسع بتتحكّم
    بالنتيجة بغضّ النظر عن الوزن المكتوب. التطبيع بالرتب بيخلّي
    الوزن يعني فعلاً اللي مكتوب.

    هاي التقنية اسمها rank fusion وهي معيارية بأنظمة التوصية الهجينة.
    """
    n = len(values)
    if n <= 1:
        return np.zeros(n)
    order = values.argsort().argsort().astype(float)   # 0 = الأصغر
    return order / (n - 1)


class RecommendationPipeline:

    def __init__(
        self,
        recipes_df: pd.DataFrame,
        model_path: Optional[str] = None,
        encoders_path: Optional[str] = None,
        topsis_top_k: int = 500,
        w_topsis: float = 0.4,
        w_taste: float = 0.4,
        w_ncf: float = 0.2,
        n_reference_users: int = 200,
        taste_path: Optional[str] = None,
    ):
        self.topsis_top_k = topsis_top_k
        self.w_topsis = w_topsis
        self.w_taste = w_taste
        self.w_ncf = w_ncf
        self.n_reference_users = n_reference_users

        # ── الطبقة 1 ──
        self.expert = DietaryExpertSystem(recipes_df)

        # ── الطبقة 3 (اختيارية: لو الموديل مدرَّب موجود) ──
        # 🛠️ إصلاح حرج: الافتراضي كان يشير لـ ncf_model_trained.pt (الموديل
        # القديم الضعيف، explicit-rating، 1.3% تفاعل حقيقي فقط — انظر
        # PROJECT_STATUS_REPORT.md §4). كل الفحوصات وملفات الإثبات
        # (PERSONALIZATION_PROOF.md، TASTE_PROFILE_PROOF.md) استخدمت
        # ncf_model_implicit_full.pt فقط عبر تمرير صريح لـ model_path —
        # لكن الافتراضي نفسه (المستخدَم فعلياً بواسطة api_interface.py،
        # test_all.py، run_pipeline.py، profile_pipeline.py، كلهم بدون
        # تمرير صريح) بقي يشير للموديل القديم. الملف القديم لسا موجود
        # بنفس الاسم (data/ncf_model_trained.pt) — لم يُحذف، فقط لم يعد
        # الافتراضي.
        data_dir = _EXPERT_ROOT / "data"
        model_path = Path(model_path or data_dir / "ncf_model_implicit_full.pt")
        encoders_path = Path(encoders_path or data_dir / "ncf_encoders_implicit_full.json")

        self.ncf = None
        self.user2idx = {}
        self.item2idx = {}

        if model_path.exists() and encoders_path.exists():
            try:
                from engine.ncf_model_v2 import NCFRecommender
                self.ncf = NCFRecommender.load(str(model_path))
                enc = json.load(open(encoders_path))
                # مفاتيح JSON دايماً نصوص -> نرجّعها int
                self.user2idx = {int(k): v for k, v in enc["user2idx"].items()}
                self.item2idx = {int(k): v for k, v in enc["item2idx"].items()}
                print(f"NeuMF loaded | {len(self.user2idx):,} users "
                      f"| {len(self.item2idx):,} recipes")
            except Exception as e:
                print(f"NeuMF not loaded ({e}) — running Expert + TOPSIS only")
        else:
            print("NeuMF model not found — running Expert + TOPSIS only")

        # ── الطبقة 2ب: ملفات الذوق الغذائي (Content-Based) ──
        taste_path = Path(taste_path or data_dir / "taste_profiles.npz")
        self.taste = None
        if taste_path.exists():
            try:
                from engine.taste_profile import TasteProfile
                self.taste = TasteProfile.load(str(taste_path))
                print(f"Taste profiles loaded | "
                      f"{len(self.taste.user_index):,} users")
            except Exception as e:
                print(f"Taste profiles not loaded ({e})")
        else:
            print("Taste profiles not found — run: python taste_profile.py --build")

    # ──────────────────────────────────────────────────────
    def _fill_reasons(self, df, profile):
        """يولّد نص السبب لأفضل الوصفات بس — مو لكل الآمنة."""
        if df is None or len(df) == 0:
            return df
        try:
            from engine.scorer import explain_recipe
            df = df.copy()
            df["_reason"] = df.apply(
                lambda r: explain_recipe(r, profile.goal), axis=1)
        except Exception:
            pass
        return df

    # ──────────────────────────────────────────────────────
    def _item_baseline(self, item_idx: np.ndarray, seen: np.ndarray) -> np.ndarray:
        """
        متوسط التقييم المتوقّع لكل وصفة عبر عيّنة مستخدمين مرجعيين.
        هاد "خط الشهرة" — بنطرحه حتى يبقى التفاعل الشخصي فقط.
        العيّنة ثابتة (seed) حتى النتائج تكون قابلة للتكرار.
        """
        n = len(item_idx)
        baseline = np.zeros(n)
        if not seen.any():
            return baseline

        known_items = item_idx[seen]
        n_ref = min(self.n_reference_users, self.ncf.num_users)
        rng = np.random.RandomState(42)
        ref_users = rng.choice(self.ncf.num_users, size=n_ref, replace=False)

        # نتوقّع لكل (مستخدم مرجعي × وصفة) ثم ناخد المتوسط لكل وصفة
        u_grid = np.repeat(ref_users, len(known_items))
        i_grid = np.tile(known_items, n_ref)
        preds = self.ncf.predict_batch(u_grid, i_grid)
        means = preds.reshape(n_ref, len(known_items)).mean(axis=0)

        baseline[seen] = means
        baseline[~seen] = means.mean() if len(means) else 0.0
        return baseline

    # ──────────────────────────────────────────────────────
    def recommend(self, profile, user_id: Optional[int] = None, top_n: int = 10,
                  custom_criteria=None):
        """
        يرجّع dict فيه:
            recipes        : DataFrame بأفضل N وصفة
            mode           : "personalized" أو "cold_start"
            stage_counts   : عدد الوصفات بعد كل طبقة
            warnings       : تحذيرات النظام الخبير
        """

        # ══ الطبقة 1: النظام الخبير ══════════════════════
        expert_out = self.expert.filter_recipes(profile, explain=False, score=False)
        safe = expert_out["safe_recipes"]

        counts = {
            "original": expert_out["total_original"],
            "after_expert": len(safe),
            "after_topsis": 0,
            "returned": 0,
        }

        if len(safe) == 0:
            return {
                "recipes": safe,
                "mode": "no_results",
                "stage_counts": counts,
                "diagnostics": {},
                "warnings": expert_out["warnings"],
                "expert_output": expert_out,
            }

        # ══ الطبقة 2: TOPSIS ═════════════════════════════
        safe = safe.copy()
        safe["_topsis_score"] = topsis_score(
            safe, goal=profile.goal, custom_criteria=custom_criteria
        )

        k = min(self.topsis_top_k, len(safe))
        candidates = safe.nlargest(k, "_topsis_score").copy()
        counts["after_topsis"] = len(candidates)

        # ══ الطبقة 3: الشخصنة (NCF/TasteProfile) — مستخرَجة لـ _personalize
        # حتى تُستخدم من هون ومن recommend_three_tier() بلا تكرار حساب
        # فلترة النظام الخبير و TOPSIS مرتين (انظر _personalize أدناه).
        personalized = self._personalize(candidates, profile, user_id, top_n)
        counts["returned"] = len(personalized["recipes"])

        return {
            "recipes": personalized["recipes"],
            "mode": personalized["mode"],
            "stage_counts": counts,
            "diagnostics": personalized["diagnostics"],
            "warnings": expert_out["warnings"],
            "expert_output": expert_out,
        }

    # ──────────────────────────────────────────────────────
    def _personalize(self, candidates, profile, user_id: Optional[int], top_n: int) -> dict:
        """
        طبقة الشخصنة (NCF للمعروف / TasteProfile للجديد) + الدمج النهائي.

        مستخرَجة من recommend() الأصلية بلا أي تغيير بالمنطق — فقط
        بارامتر candidates بدل الاعتماد على متغيّر محلي، حتى تقدر
        recommend() و recommend_three_tier() تشاركا نفس مجموعة المرشّحين
        (_topsis_score محسوبة مسبقاً) بلا إعادة حساب فلترة/TOPSIS مرتين.

        يرجّع dict: {"recipes", "mode", "diagnostics"} فقط — stage_counts/
        warnings/expert_output من مسؤولية المستدعي (عنده أصلاً expert_out).
        """
        candidates = candidates.copy()

        # ══ NeuMF ══════════════════════════════
        known_user = (
            self.ncf is not None
            and user_id is not None
            and int(user_id) in self.user2idx
        )

        if known_user:
            uidx = self.user2idx[int(user_id)]

            # الوصفات اللي ما حدا قيّمها من قبل ما إلها index
            recipe_ids = candidates["RecipeId"].astype("int64").to_numpy()
            item_idx = np.array([self.item2idx.get(int(r), -1) for r in recipe_ids])
            seen = item_idx >= 0

            ncf_raw = np.full(len(candidates), np.nan)
            if seen.any():
                ncf_raw[seen] = self.ncf.predict_batch(
                    np.full(seen.sum(), uidx), item_idx[seen]
                )

            # الوصفات المجهولة تاخد متوسط المعروفة (حياد، مو صفر)
            fill = np.nanmean(ncf_raw) if seen.any() else 2.5
            ncf_raw = np.where(np.isnan(ncf_raw), fill, ncf_raw)

            candidates["_ncf_score"] = ncf_raw
            candidates["_ncf_known"] = seen

            # ── معالجة popularity bias ────────────────────
            # التقييم الخام = شهرة الوصفة + كرم المستخدم + التفاعل.
            # أول جزئين متطابقين لكل المستخدمين، فبيعطوا نفس الترتيب.
            # إشارة الشخصنة الحقيقية هي الجزء الثالث فقط، ومنعزله
            # بطرح متوسط توقّعات مستخدمين مرجعيين لنفس الوصفة:
            #
            #     personal(u, i) = pred(u, i) - mean_v[ pred(v, i) ]
            #
            # يعني: "قديش هالمستخدم بيحب هالوصفة أكتر من العادي؟"
            item_baseline = self._item_baseline(item_idx, seen)
            personal = ncf_raw - item_baseline

            candidates["_ncf_baseline"] = item_baseline
            candidates["_ncf_personal"] = personal

            candidates["_ncf_rank"] = _rank_norm(personal)
            diagnostics = {
                "ncf_coverage": f"{seen.sum()}/{len(candidates)} "
                                f"({seen.mean() * 100:.0f}%)",
                "ncf_personal_spread": round(float(personal.max() - personal.min()), 4),
            }
        else:
            candidates["_ncf_rank"] = np.nan
            diagnostics = {}

        # ── الذوق الغذائي (Content-Based) ───────────────
        has_taste = (
            self.taste is not None
            and user_id is not None
            and self.taste.knows(user_id)
        )
        if has_taste:
            taste_sim = self.taste.score(user_id, candidates)
            candidates["_taste_score"] = taste_sim
            candidates["_taste_rank"] = _rank_norm(taste_sim)
            diagnostics["taste_spread"] = round(
                float(taste_sim.max() - taste_sim.min()), 4)
        else:
            candidates["_taste_rank"] = np.nan

        # ── الدمج: نوزّع الأوزان على الإشارات المتوفّرة فقط ──
        t_rank = _rank_norm(candidates["_topsis_score"].to_numpy())
        candidates["_topsis_rank"] = t_rank

        signals = [(t_rank, self.w_topsis)]
        if has_taste:
            signals.append((candidates["_taste_rank"].to_numpy(), self.w_taste))
        if known_user:
            signals.append((candidates["_ncf_rank"].to_numpy(), self.w_ncf))

        total_w = sum(w for _, w in signals)
        candidates["_final_score"] = sum(v * w for v, w in signals) / total_w

        diagnostics["topsis_spread"] = round(
            float(candidates["_topsis_score"].max()
                  - candidates["_topsis_score"].min()), 4)
        diagnostics["signals"] = (
            f"topsis{'+taste' if has_taste else ''}{'+ncf' if known_user else ''}"
        )
        mode = "personalized" if (has_taste or known_user) else "cold_start"

        # ══ الترتيب النهائي ══════════════════════════════
        result = candidates.nlargest(top_n, "_final_score").reset_index(drop=True)
        result = self._fill_reasons(result, profile)
        result["_rank"] = np.arange(1, len(result) + 1)

        return {"recipes": result, "mode": mode, "diagnostics": diagnostics}

    # ──────────────────────────────────────────────────────
    # ⚠️  STALE — do not use for new work. Predates the TasteProfile
    #     integration: its cold-start branch below only does plain TOPSIS
    #     ranking, with no taste-based personalization branch at all (unlike
    #     recommend()/recommend_three_tier(), which are the current, tested
    #     paths). Kept only because engine/test_all.py's test #7 still
    #     exercises it as a regression check on the older 4-layer shape.
    def recommend_by_layer(self, profile, user_id=None, top_n=10,
                           custom_criteria=None):
        """
        يرجّع نتائج كل طبقة لحالها — للتطبيق اللي بيعرض 3 أقسام.

        ملاحظة أداء: هاي أبطأ من recommend() لأن تبويب "النظام الخبير"
        بيحتاج درجة لكل وصفة آمنة، والدرجة بتنحسب صف-بصف. استخدمي
        recommend() للمسار الأساسي، و recommend_by_layer() لشاشة
        التبويبات الأربعة بس.

        يرجّع dict:
            expert      : أفضل N حسب النظام الخبير (السلامة الطبية)
            topsis      : أفضل N حسب التوازن الغذائي
            personalized: أفضل N حسب التفضيل الشخصي (أو None)
            combined    : النتيجة النهائية المدمجة
            mode, stage_counts, warnings

        كل طبقة بترتّب **نفس** مجموعة الوصفات الآمنة بمعيار مختلف.
        الطبقة الأولى (السلامة) مطبَّقة على الكل — ما في وصفة خطرة
        بأي قائمة.
        """
        expert_out = self.expert.filter_recipes(profile, explain=False)
        safe = expert_out["safe_recipes"]

        counts = {
            "original": expert_out["total_original"],
            "after_expert": len(safe),
            "after_topsis": 0,
            "returned": 0,
        }
        empty = {
            "expert": safe, "topsis": safe,
            "personalized": None, "combined": safe,
            "mode": "no_results", "stage_counts": counts,
            "warnings": expert_out["warnings"],
        }
        if len(safe) == 0:
            return empty

        # ── الطبقة 1: ترتيب النظام الخبير ──
        safe = safe.copy()
        layer_expert = safe.nlargest(top_n, "_expert_score").reset_index(drop=True)

        # ── الطبقة 2: ترتيب TOPSIS ──
        safe["_topsis_score"] = topsis_score(
            safe, goal=profile.goal, custom_criteria=custom_criteria
        )
        layer_topsis = safe.nlargest(top_n, "_topsis_score").reset_index(drop=True)

        # ── الطبقة 3: ترتيب NeuMF (على مرشّحي TOPSIS) ──
        k = min(self.topsis_top_k, len(safe))
        candidates = safe.nlargest(k, "_topsis_score").copy()
        counts["after_topsis"] = len(candidates)

        layer_personal = None
        known = (self.ncf is not None and user_id is not None
                 and int(user_id) in self.user2idx)

        if known:
            uidx = self.user2idx[int(user_id)]
            rids = candidates["RecipeId"].astype("int64").to_numpy()
            iidx = np.array([self.item2idx.get(int(r), -1) for r in rids])
            seen = iidx >= 0

            raw = np.full(len(candidates), np.nan)
            if seen.any():
                raw[seen] = self.ncf.predict_batch(
                    np.full(seen.sum(), uidx), iidx[seen])
            fill = np.nanmean(raw) if seen.any() else 2.5
            raw = np.where(np.isnan(raw), fill, raw)

            base = self._item_baseline(iidx, seen)
            personal = raw - base

            candidates["_ncf_score"] = raw
            candidates["_ncf_personal"] = personal
            candidates["_ncf_known"] = seen
            layer_personal = candidates.nlargest(
                top_n, "_ncf_personal").reset_index(drop=True)

            t_rank = _rank_norm(candidates["_topsis_score"].to_numpy())
            n_rank = _rank_norm(personal)
            candidates["_final_score"] = (
                self.w_topsis * t_rank + self.w_ncf * n_rank)
            mode = "personalized"
        else:
            candidates["_final_score"] = _rank_norm(
                candidates["_topsis_score"].to_numpy())
            mode = "cold_start"

        combined = candidates.nlargest(top_n, "_final_score").reset_index(drop=True)
        combined["_rank"] = np.arange(1, len(combined) + 1)
        layer_expert = self._fill_reasons(layer_expert, profile)
        layer_topsis = self._fill_reasons(layer_topsis, profile)
        layer_personal = self._fill_reasons(layer_personal, profile)
        combined = self._fill_reasons(combined, profile)
        counts["returned"] = len(combined)

        return {
            "expert": layer_expert,
            "topsis": layer_topsis,
            "personalized": layer_personal,
            "combined": combined,
            "mode": mode,
            "stage_counts": counts,
            "warnings": expert_out["warnings"],
        }

    # ──────────────────────────────────────────────────────
    def recommend_three_tier(
        self, profile, user_id: Optional[int] = None,
        expert_n: int = 500, topsis_n: int = 500, final_n: int = 30,
        custom_criteria=None,
    ):
        """
        يرجّع ثلاث قوائم مستقلّة الحجم — لتطبيق الموبايل بثلاث تبويبات:

            expert_system   : أفضل expert_n وصفة حسب _expert_score
                              (نفس ترتيب النظام الخبير الداخلي — scorer.py)
            topsis          : أفضل topsis_n وصفة حسب _topsis_score
            recommendations : أفضل final_n — بنفس منطق الشخصنة تماماً
                              (NCF للمعروف / TasteProfile للمستخدم الجديد)
                              عبر _personalize() المشتركة مع recommend()

        ملاحظة أداء (مُصلَحة): النظام الخبير و TOPSIS كانا يُحسَبان هون
        من جديد، ثم مرة ثانية بالكامل داخل استدعاء recommend() منفصل —
        تكرار حقيقي غير ضروري (فلترة كاملة + TOPSIS مرتين). الآن يُحسَبان
        مرة واحدة فقط هون، وتُشارَك نفس مجموعة safe/candidates المُقيَّمة
        مع _personalize() للتبويب الثالث. recommend() نفسها غير متأثرة —
        لسا بتحسب فلترتها الخاصة (score=False) لأنها ما بتحتاج
        _expert_score أصلاً.
        """
        expert_out = self.expert.filter_recipes(profile, explain=False, score=True)
        safe = expert_out["safe_recipes"]

        if len(safe) == 0:
            return {
                "expert_system": safe,
                "topsis": safe,
                "recommendations": safe,
                "mode": "no_results",
                "stage_counts": {
                    "original": expert_out["total_original"],
                    "after_expert": 0,
                    "expert_tier_returned": 0,
                    "topsis_tier_returned": 0,
                    "final_returned": 0,
                },
                "diagnostics": {},
                "warnings": expert_out["warnings"],
            }

        safe = safe.copy()
        expert_tier = safe.nlargest(
            min(expert_n, len(safe)), "_expert_score"
        ).reset_index(drop=True)

        safe["_topsis_score"] = topsis_score(
            safe, goal=profile.goal, custom_criteria=custom_criteria
        )
        topsis_tier = safe.nlargest(
            min(topsis_n, len(safe)), "_topsis_score"
        ).reset_index(drop=True)

        # ── التبويب الثالث: نفس مجموعة safe المُقيَّمة أعلاه، بلا فلترة
        # أو TOPSIS إضافية — _personalize() هي نفسها المستخدَمة بـ recommend()
        k = min(self.topsis_top_k, len(safe))
        candidates = safe.nlargest(k, "_topsis_score").copy()
        personalized = self._personalize(candidates, profile, user_id, final_n)

        return {
            "expert_system": expert_tier,
            "topsis": topsis_tier,
            "recommendations": personalized["recipes"],
            "mode": personalized["mode"],
            "diagnostics": personalized["diagnostics"],
            "stage_counts": {
                "original": expert_out["total_original"],
                "after_expert": len(safe),
                "expert_tier_returned": len(expert_tier),
                "topsis_tier_returned": len(topsis_tier),
                "final_returned": len(personalized["recipes"]),
            },
            "warnings": expert_out["warnings"],
        }

    # ──────────────────────────────────────────────────────
    @staticmethod
    def explain(row) -> str:
        """سطر شرح لكل وصفة — مفيد للواجهة وللعرض قدام الدكتور."""
        parts = ["تصفية طبية: مقبولة"]
        parts.append(f"توازن غذائي (TOPSIS) {row['_topsis_score']:.3f}")
        if "_ncf_personal" in row and pd.notna(row.get("_ncf_personal")):
            tag = "" if row.get("_ncf_known", True) else " (تقدير)"
            d = row["_ncf_personal"]
            direction = "أعلى" if d >= 0 else "أقل"
            parts.append(f"تفضيلك المتوقّع {abs(d):.2f} {direction} من المعدّل{tag}")
        if "_reason" in row and row["_reason"]:
            parts.append(str(row["_reason"]))
        return " | ".join(parts)