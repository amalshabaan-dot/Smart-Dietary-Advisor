"""
filtering_engine.py — Smart Dietary Advisor v4.1 — NO-RECURSION EDITION (FIXED)
================================================================================
خالٍ من العودية recursion داخل هذا الملف.

البدائل:
    - التكرار على الأعمدة/القواعد    → functools.reduce داخل _fold
    - البحث عن أول عمود موجود        → numpy masking داخل _first_present
    - التفرّع الثنائي                → فهرسة قاموس _pick / _do
    - any(...) على المصطلحات          → عمليات نصية موجّهة عبر numpy / pandas
    - الفلترة بالـ DataFrame         → boolean masking vectorized

السلوك مطابق منطقياً للنسخة السابقة من DietaryExpertSystem.filter_recipes.

🛠️ إصلاح (الإصدار المُصحَّح): _first_present كانت تستدعي .item() على
   found[0] الذي هو عنصر نصي عادي (str) ناتج من np.array(..., dtype=object)،
   و str لا تملك method اسمها .item() (هذه خاصة بـ numpy scalar/torch tensor
   فقط) — كانت ترمي AttributeError فوراً عند أول استدعاء للنظام. الحل:
   إزالة .item() لأنها غير ضرورية أساساً، found[0] جاهز كـ str مباشرة.
"""

import re
from functools import reduce
from typing import Optional, List, Callable, Any

import pandas as pd
import numpy as np

from core.user_profile import UserProfile
from core.constants import NUTRIENT_COLS
from rules.halal_and_allergies import HALAL_BLACKLIST
from rules.goals_and_preferences import GOAL_VECTORS, get_healthy_diet_style
from rules.medical_rules import MEDICAL_RULES
from engine.rule_builder import get_applicable_rules
from engine.scorer import score_recipe, explain_recipe
# NCF removed: الشخصنة صارت بمرحلة منفصلة (pipeline.py)


# ══════════════════════════════════════════════════════════════
# خريطة ترجمة خيار الواجهة → القيمة الحقيقية بعمود MealType
# ══════════════════════════════════════════════════════════════
# 🛠️ مكتشَفة بالاستخدام الفعلي: عمود MealType بالبيانات الحقيقية
# يحوي فقط 4 قيم: MainDish, Other, Drink, Breakfast. لا توجد قيمة
# "lunch" أو "dinner" حرفياً. الترجمة هنا توحَّد بين هذا الملف
# وscorer.py (انظر _meal_type_score هناك) لضمان عدم تناقض الفلتر
# مع نظام التقييم.
MEAL_TYPE_DATA_MAP = {
    "breakfast": "Breakfast",  # موجودة أصلاً بالبيانات، تطابق مباشرة
    "lunch":     "MainDish",   # لا يوجد تصنيف غداء مستقل بالبيانات
    "dinner":    "MainDish",   # لا يوجد تصنيف عشاء مستقل بالبيانات
}


# ══════════════════════════════════════════════════════════════
# نمط استبعاد وصفات الحيوانات — regex خام، تغطية شاملة
# ══════════════════════════════════════════════════════════════
# 🛠️ تطوّر النمط عبر مرحلتين (كل مرحلة مكتشَفة بالاستخدام الفعلي
# والفحص المنهجي):
#   مرحلة 1: غطّت فقط Dog/Cat/Puppy/Kitten/Pet/Horse بعبارات متلاصقة
#   دقيقة جداً — فاتت "Dog Biscuit Treats" (كلمة بالمنتصف).
#   مرحلة 2 (هذه): توسيع شامل لكل الحيوانات الشائعة بوصفات "طعام
#   حيوانات" حقيقية على الإنترنت — مقسَّمة لفئتين:
#     PET_ONLY_ANIMALS: حيوانات أليفة/منزلية نادراً تكون اسم طبق
#       إنسان (كلاب، قطط، خيول، طيور زينة، هامستر، خنازير غينيا،
#       أرانب، نمس، سلاحف، سحالي) — تُحجب بمجرد وجود سياق "طعام/علاج"
#       بجانبها بالجملة.
#     SENSITIVE_ANIMALS: حيوانات هي أيضاً أطعمة إنسان شائعة جداً
#       (سمك، دجاج، خنزير، بقر) — تُحجب فقط بسياق صريح جداً لا يُستخدم
#       أبداً بأسماء أطباق إنسان (kibble/pellets/flakes/treats، أو
#       تحديداً "fish food")، مع استثناء صريح لـ"biscuits" (أطباق
#       إنسان حقيقية شهيرة مثل "Chicken Biscuits") و"chow" (حلوى
#       إنسان شهيرة "Puppy Chow") من قوائم السياق المشترك.
PET_ONLY_ANIMALS = (
    r"dogs?|puppy|puppies|doggie|doggy"
    r"|cats?|kittens?|kitty"
    r"|horses?|ponies|pony"
    r"|birds?|parrots?|budgies?|canar(?:y|ies)"
    r"|hamsters?|guinea pigs?"
    r"|rabbits?|bunn(?:y|ies)"
    r"|ferrets?"
    r"|turtles?|lizards?|reptiles?|snakes?"
    r"|livestock|chicks?|goldfish"
)
STANDALONE_PET_WORDS = r"doggie|doggy|kitty|livestock|goldfish"
SENSITIVE_ANIMALS = r"fish|chicken|pigs?|cows?|cattle"
_ANIMAL_CONTEXT = r"treats?|foods?|biscuits?|training|kibble|pellets?|flakes?|feeds?"

# 🛠️ تطوّر النمط عبر فحص شامل بمئات السيناريوهات (كل خطوة مكتشَفة
# بفحص منهجي فعلي، لا تخمين):
#   - \W* للفواصل: يسمح بترقيم بين الحيوان والسياق (شرطة، فاصلة،
#     نقطتين، تعجب) لا فقط مسافة واحدة صريحة.
#   - (?:'s)? للملكية: "Dog's"، "Dogs'" تُطابَق بشكل صحيح.
#   - (?:\w+\W+){0,2} لكلمتين وسط: يغطي "Dog's Favorite Birthday
#     Treats" أو "Chick Starter Feed"، حد أقصى كلمتين لمنع تسرّب
#     مفرط لاحتمالات substring بعيدة.
#   - ⚠️ \b صريح فوراً بعد كل اسم حيوان (قبل الملكية/الفاصل) — إصلاح
#     حاسم: غيابه كان يسمح بالتحام حرفي مباشر، فـ"chick" التحمت بـ
#     "en" من "chicken" وحوّلت "Chicken Biscuits" (طبق إنسان حقيقي
#     شهير) لتسرّب محجوب بالخطأ. \b هنا يضمن فصلاً حقيقياً للكلمة.
_POSSESSIVE = r"(?:'s)?"
_SEP = r"[\W]+"
_OPTIONAL_MIDDLE_WORDS = r"(?:\w+\W+){0,2}"

PET_RECIPE_PATTERN = (
    rf"\bfor (?:my |your |our )?(?:{PET_ONLY_ANIMALS}|pets?)\b"
    rf"|\b(?:{PET_ONLY_ANIMALS})\b{_POSSESSIVE}{_SEP}{_OPTIONAL_MIDDLE_WORDS}(?:{_ANIMAL_CONTEXT})"
    rf"|\bpet\b{_POSSESSIVE}{_SEP}(?:treats?|foods?)\b"
    rf"|\bfish food\b"
    rf"|\b(?:{STANDALONE_PET_WORDS})\b"
    rf"|\b(?:{SENSITIVE_ANIMALS})\b{_POSSESSIVE}{_SEP}{_OPTIONAL_MIDDLE_WORDS}"
    rf"(?:treats?|kibble|pellets?|flakes?|feeds?)\b"
)


# ══════════════════════════════════════════════════════════════
# نمط استبعاد "وصفات" غير غذائية (عناية بالبشرة، علاجات موضعية)
# ══════════════════════════════════════════════════════════════
# 🛠️ تطوّر النمط عبر فحص شامل لكل 384,541 وصفة بالبيانات الحقيقية
# (لا تخمين): "Victorian Facial Scrub" كانت الاكتشاف الأول، والفحص
# الشامل اللاحق صنّف كل كلمة مشتبه بها بدقة:
#   ✅ أُبقيت (خطر حقيقي مؤكَّد بمراجعة كل تطابقاتها الفعلية):
#      scrub, lip balm, shampoo, lotion (بصيغها المحدَّدة), vapor
#      rub, salve, ointment, perfume, deodorant.
#   ❌ أُزيلت بالكامل (false positive غالب جداً بالبيانات الحقيقية):
#      "polish" (261 من 261 = الجنسية البولندية: Polish Sausage)،
#      "candle" (كله "Candle Salad" طبق كلاسيكي بشكل شمعة)،
#      "cologne" (اسم مدينة ألمانية: Cologne Style Potato Pancakes)،
#      "play dough/playdough" (كله "Edible" صراحة)، "slime" (مشروبات
#      بأسماء مرحة كـ"Slime Smoothie")، "cleaner"/"soap"/"potpourri"
#      (نسبة الأطباق المجازية فيها أعلى بكثير من المنتجات الحقيقية،
#      فاستبعادها بالكامل أسلم من خطر false positive أوسع).
NON_FOOD_TERMS = (
    r"scrub|face mask|facial mask|lip balm|lip scrub"
    r"|bath bomb|bath salt|bath oil|body butter|body lotion"
    r"|hair mask|hair treatment|shampoo"
    r"|facial (?:cleansing )?lotion|suntan lotion|moisturizing lotion"
    r"|healing lotion|oil lotion"
    r"|cough drop|vapor rub|salve|ointment"
    r"|solid perfume|deodorant"
)
# كلمات مؤشّر طعام: لو ظهرت بنفس الاسم، فالوصفة طبق إنسان حقيقي —
# (لاحظ: "chocolate" أُزيلت عمداً من هذه القائمة، لأن "Chocolate Lip
# Balm" يجب أن تُحجب رغم النكهة المذكورة، فهو منتج بشرة حقيقي).
_FOOD_INDICATOR_WORDS = (
    r"cake|cookies?|cupcakes?|brownies?|dessert|candy"
    r"|cocktail|pie|tart|muffins?|chowder|soup|salad|sandwich|sauce|dip"
)
NON_FOOD_RECIPE_PATTERN = rf"\b(?:{NON_FOOD_TERMS})\b"


# ══════════════════════════════════════════════════════════════
# أدوات بديلة عن بنى التحكم
# ══════════════════════════════════════════════════════════════

def _pick(cond, when_true, when_false):
    """بديل التعبير الثلاثي."""
    return {True: when_true, False: when_false}[bool(cond)]


def _do(cond, do_true: Callable, do_false: Callable):
    """بديل if/else تنفيذي: ينفّذ الدالة المناسبة للشرط."""
    return {True: do_true, False: do_false}[bool(cond)]()


def _fold(seq, acc, fn: Callable[[Any, Any], Any]):
    """تطبيق fn على عناصر seq دون عودية ودون for/while صريحة."""
    return reduce(lambda accumulator, item: fn(accumulator, item), list(seq), acc)


def _first_present(df_cols, candidates: List[str]) -> Optional[str]:
    """
    أول اسم من candidates موجود في الأعمدة — numpy masking دون عودية.
    🛠️ مُصحَّحة: found[0] هو str عادي (ضمن dtype=object array)، وليس
    numpy scalar، فلا يحتاج .item() — استدعاؤها كان يكسر الدالة فوراً.
    """
    cand = np.array(candidates, dtype=object)
    mask = np.isin(cand, list(df_cols))
    found = cand[mask]
    return _pick(len(found) > 0, found[0], None)


def _build_terms_pattern(terms: List[str]) -> str:
    """
    يبني نمط regex بحدود كلمة (\\b) مرة واحدة من قائمة مصطلحات.
    🛠️ إصلاح أداء: كانت _has_any_terms تبني هذا النمط من الصفر داخل
    كل استدعاء .apply() لكل صف على حدة (384,541 مرة!) — هذا كان يرفع
    زمن التنفيذ من أجزاء الثانية إلى عشرات الثواني/دقائق لكل قائمة
    مصطلحات. الحل: نبني النمط مرة واحدة هنا، ونمرره جاهزاً.

    🛠️ إصلاح إضافي (مكتشَف بالاستخدام الفعلي): "Grilled Scallops" لم
    تكن تُحجب عن مستخدم نباتي لأن \\bscallop\\b لا يطابق "Scallops"
    (الجمع) — \\b بعد "scallop" لا يعتبر "s" التالية حدّاً صحيحاً.
    أضفنا "s?" اختيارية لنهاية كل مصطلح: تطابق "Scallops"، "Eggs"،
    "Mayonnaises" دون كسر حماية "Eggplant"/"Wheatgrass" (لأن "plant"
    أو "grass" أطول من حرف "s" وحيد، فالنمط لا يتقدّم بعدها أصلاً).
    """
    has_terms = len(terms) > 0
    safe_terms = terms if has_terms else [""]
    return "|".join(r"\b" + re.escape(t.lower()) + r"s?\b" for t in safe_terms)


_LC_COL_NAMES = {"_lc_name", "_lc_kw", "_lc_meal", "_lc_ing"}


def _text_matches_pattern_vectorized(series: pd.Series, pattern: str) -> pd.Series:
    """
    قناع بوولياني مُسرَّع (vectorized) عبر str.contains بدل .apply()
    صف-بصف — أسرع بمراحل على أعمدة كبيرة (384K+ صف)، مع نفس دقة
    حدود الكلمة في النمط الممرَّر.
    """
    # لو العمود محسوب مسبقاً (بيبلّش بـ _lc_) منتخطّى fillna/astype/lower
    # لأنها بتكلّف تحويل 384 ألف نص بكل استدعاء.
    if getattr(series, "name", None) in _LC_COL_NAMES:
        return series.str.contains(pattern, regex=True, na=False)
    return series.fillna("").astype(str).str.lower().str.contains(pattern, regex=True, na=False)


def _has_any_terms(text: str, terms: List[str]) -> bool:
    """
    نسخة "صف واحد" (تُستخدم فقط حين لا يمكن التجميع المُسرَّع، مثل
    القوائم Python الحقيقية لا النصوص). تبني النمط من terms مباشرة —
    تبقى صحيحة لكنها أبطأ من _text_matches_pattern_vectorized إذا
    استُخدمت بكثرة؛ المسار الأساسي بالفلترة الآن يستخدم النسخة
    المُسرَّعة مباشرة (انظر _filter_ing).
    """
    pattern = _build_terms_pattern(terms)
    return bool(re.search(pattern, str(text).lower()))


# ══════════════════════════════════════════════════════════════
# النظام الخبير
# ══════════════════════════════════════════════════════════════


_LC_CACHE_COLS = {
    "Name": "_lc_name",
    "KeywordsList": "_lc_kw",
    "MealType": "_lc_meal",
}



def _add_lowercase_cache(df):
    """
    يحسب النسخ الصغيرة (lowercase) مرة وحدة عند التهيئة.

    قبل: كل استعلام كان يعمل .str.lower() على 384 ألف صف عدة مرات.
    بعد: بتنحسب مرة، وبترافق الصفوف تلقائياً وقت التصفية.
    """
    for src, dst in _LC_CACHE_COLS.items():
        if src in df.columns and dst not in df.columns:
            df[dst] = df[src].fillna("").astype(str).str.lower()
    return df


class DietaryExpertSystem:

    def __init__(self, df: pd.DataFrame, train_ncf: bool = False):
        self.df = df.copy().reset_index(drop=True)
        _add_lowercase_cache(self.df)
        self._normalize_columns()
        self._ing_col = self._detect_ingredient_column()
        if self._ing_col and "_lc_ing" not in self.df.columns:
            self.df["_lc_ing"] = (self.df[self._ing_col]
                                  .fillna("").astype(str).str.lower())
        print(f"Expert System Ready | {len(self.df):,} recipes loaded")

        _do(
            bool(self._ing_col),
            lambda: print(f"   Ingredient column: '{self._ing_col}'"),
            lambda: None,
        )


    # ──────────────────────────────────────────────────────
    def _normalize_columns(self):
        cols = NUTRIENT_COLS + ["Rating", "HealthScore"]
        present = list(np.array(cols)[np.isin(cols, list(self.df.columns))])

        def conv(_, col):
            self.df[col] = pd.to_numeric(self.df[col], errors="coerce")
            return None

        _fold(present, None, conv)

    def _detect_ingredient_column(self) -> Optional[str]:
        return _first_present(
            self.df.columns,
            ["IngredientsList", "RecipeIngredientParts", "Ingredients"],
        )

    def _text_has_any(self, raw, terms: List[str]) -> bool:
        """آمن مع NaN والقوائم — بلا if/comprehension."""
        is_nan = isinstance(raw, float) and np.isnan(raw)
        bad = (raw is None) or is_nan

        def good():
            text = _pick(isinstance(raw, list), " ".join(map_safe(raw)), str(raw))
            return _has_any_terms(text, terms)

        return {True: (lambda: False), False: good}[bad]()

    def _build_name_pattern(self, terms: List[str]) -> str:
        """نمط regex من المصطلحات الأطول من حرفين — بلا comprehension."""
        arr = np.array(_pick(len(terms) > 0, terms, []), dtype=object).astype(str)
        keep = np.array(list(np.char.str_len(arr) > 2))
        filtered = arr[keep].tolist()
        return _join_escaped(filtered, word_boundary=True, escape=True)

    # ══════════════════════════════════════════════════════
    def filter_recipes(self, profile: UserProfile,
                       explain: bool = True,
                       score: bool = True) -> dict:
        """
        explain=False يتخطّى توليد نص السبب لكل وصفة.
        score=False   يتخطّى حساب درجة النظام الخبير لكل وصفة.

        الاثنين بيمشوا صف-بصف. مستخدم بلا قيود طبية ممكن يخلّي
        عشرات آلاف الصفوف تمرّ، فالتكلفة بتصير كبيرة بلا فايدة:
        recommend() بيرتّب بـ TOPSIS مش بدرجة النظام الخبير.

        توليد الشرح بيمشي صف-بصف، وعلى مستخدم بلا قيود طبية ممكن
        يوصل لعشرات آلاف الصفوف. الـ pipeline بيمرّر explain=False
        وبيولّد الشرح لأفضل N وصفة بس بالنهاية.
        """
        rules = get_applicable_rules(profile)
        df    = self.df.copy()

        # ══ 0: استبعاد وصفات الحيوانات ════════════════════
        # 🛠️ إصلاح bug خطير: القائمة الأصلية تحتوي عبارات متلاصقة
        # دقيقة جداً ("dog treats") لا تطابق أسماء حقيقية بها كلمة
        # وصفية بالمنتصف مثل "Microwave Dog Biscuit Treats" — ظهرت
        # فعلياً بنتائج حقيقية لمستخدمة حامل! الحل: نمط regex خام
        # (PET_RECIPE_PATTERN أدناه) يطابق "dog"/"cat" متبوعة بأي من
        # كلمات سياق الحيوانات (biscuit/treat/food/training) ضمن نفس
        # الجملة لا بالتلاصق الحرفي فقط، مع حماية صريحة لأسماء طعام
        # إنسان شهيرة تحوي "dog" (Hot Dog، Corn Dog) أو "cat" (Cat's
        # Tongue Cookies) عبر عدم مطابقتها أصلاً بالنمط الجديد.
        not_pet_mask = ~df["_lc_name"].str.contains(
            PET_RECIPE_PATTERN, regex=True, na=False
        )
        df = df[not_pet_mask]

        # ══ 0ب: استبعاد "وصفات" غير غذائية ════════════════
        # 🛠️ إصلاح bug خطير: "Victorian Facial Scrub" (مقشّر وجه) ظهر
        # فعلياً بنتائج إفطار حقيقية! نطبّق نفس منطق المؤشر الغذائي
        # المستثني (Bath Bomb Cake تبقى ظاهرة، لكن Victorian Facial
        # Scrub المجرّدة تُحجب) بدون شرط إجرائي — عبر بناء قناعين
        # ودمجهما بعملية منطقية واحدة.
        matches_nonfood = df["_lc_name"].str.contains(
            NON_FOOD_RECIPE_PATTERN, regex=True, na=False
        )
        has_food_indicator = df["_lc_name"].str.contains(
            _FOOD_INDICATOR_WORDS, regex=True, na=False
        )
        not_nonfood_mask = ~(matches_nonfood & ~has_food_indicator)
        df = df[not_nonfood_mask]

        # ══ 0ج: استبعاد إضافي عبر تصنيف KeywordsList الأصلي ══
        # 🛠️ إصلاح bug تاسع وعشرون (مكتشَف بفحص شامل لبيانات حقيقية):
        # 8 من 10 وصفات فحصناها (Avocado Mask، Honey Hair Softener،
        # Cranberry Lip Gloss...) كانت تفلت تماماً من فحص الاسم أعلاه
        # لأن أسماءها بريئة ظاهرياً ولا تحتوي أي كلمة من NON_FOOD_TERMS
        # — لكن مصدر البيانات نفسه صنّفها مسبقاً بعمود KeywordsList
        # بقيمة "bath/beauty" صراحة، وهو دليل قاطع لا يعتمد على تخمين
        # نمط نصي للاسم. هذا فحص مستقل (طبقة حماية ثانية)، يعمل حتى
        # لو KeywordsList غير موجود بالبيانات (يُتخطّى بأمان).
        has_keywords_col = "KeywordsList" in df.columns
        NON_FOOD_KEYWORD_PATTERN = r"bath/beauty"

        def exclude_by_keywords():
            kw = df["_lc_kw"]
            matches_kw = kw.str.contains(NON_FOOD_KEYWORD_PATTERN, regex=True, na=False)
            return df[~matches_kw]

        df = _do(has_keywords_col, exclude_by_keywords, lambda: df)

        # ══ 1: فلتر الحلال (المكونات) ═════════════════════
        df = _do(
            bool(self._ing_col),
            lambda: _filter_ing(df, "_lc_ing", HALAL_BLACKLIST, self._text_has_any),
            lambda: df,
        )

        # ══ 1ب: فلتر الحلال (الاسم) ═══════════════════════
        HALAL_NAME_BLACKLIST = [
            "pork", "bacon", "ham", "lard",
            "pepperoni", "salami", "prosciutto", "pancetta",
            "chorizo", "pig", "swine",
            "wine", "beer", "alcohol", "vodka", "rum", "gin",
            "whiskey", "whisky", "champagne", "liqueur",
            "brandy", "tequila", "sake", "bourbon",
        ]
        df = _filter_name_contains(df, HALAL_NAME_BLACKLIST, word_boundary=True)

        # ══ 2: أعمدة الحساسيات ════════════════════════════
        # 🛠️ إصلاح: _pick تُقيّم كل الوسيطين فوراً (ليست lambda)، لذلك
        # كانت d[d.get(col) == False] تُنفَّذ حتى عندما col غير موجود
        # بالأعمدة (present=False) — وبما أن d.get(col) ترجع None عند
        # الغياب، فـ None == False ترجع False (scalar)، فيحاول d[False]
        # البحث عن عمود اسمه "False" فيكرّش بـ KeyError. الحل: نبني
        # القناع كقيمة واحدة سليمة دائماً (Series صحيحة بكل الأحوال)
        # بدل تمرير تعبير d[...] جاهز لـ _pick.
        def drop_allergy(d, col):
            present = col in d.columns
            mask = d[col] == False if present else pd.Series(True, index=d.index)
            return d[mask]

        df = _fold(rules["allergy_filters"], df, drop_allergy)

        # ══ 2ب: استبعاد وصفات "مجهولة المكونات" لمستخدمي الحساسية ══
        # 🛠️ إصلاح bug خطير (مكتشَف بفحص شامل للبيانات الحقيقية):
        # 1,232 وصفة (0.32%) عمود IngredientsList فيها فارغ تماماً
        # ('[]')، وتأكَّد بالفحص أن أعمدة الحماية الأولى (HasLactose،
        # HasGluten، HasNuts، HasSoy، HasSeafood) محسوبة من نفس
        # المصدر الفارغ، فكلها False بنسبة 100% لهذه الوصفات بالذات —
        # بينما التوزيع الطبيعي لكامل القاعدة يقول 59.5% فيها حليب،
        # 29.6% فيها غلوتين، إلخ. يعني كلا طبقتي الحماية (العمود +
        # الفحص النصي) معطّلتان معاً، فلا توجد أي وسيلة موثوقة للتأكد
        # من خلو هذه الوصفات من مسبّبات الحساسية. الحل الأسلم طبياً:
        # نستبعدها بالكامل، لكن فقط لمستخدم لديه حساسية واحدة على
        # الأقل (لا نخسر هذه الوصفات بلا داعٍ لمن لا يحتاج الحماية).
        has_any_allergy = len(rules["allergy_filters"]) > 0
        ingredients_present = bool(self._ing_col) and (self._ing_col in df.columns)

        def exclude_unknown_ingredients():
            raw = df[self._ing_col].fillna("").astype(str).str.strip()
            is_empty = raw.isin(["", "[]", "['']"])
            return df[~is_empty]

        df = _do(
            has_any_allergy and ingredients_present,
            exclude_unknown_ingredients,
            lambda: df,
        )

        # ══ 3: الحدود الرقمية ═════════════════════════════
        df = _fold(
            list(rules["numeric_rules"].items()),
            df,
            _apply_numeric_rule,
        )

        # ══ 4: تقييد البروتين غير الواقعي ═════════════════
        df = _do(
            "ProteinContent" in df.columns,
            lambda: df[df["ProteinContent"] <= 80],
            lambda: df,
        )

        # ══ 4ب: فلترة نوع الوجبة ══════════════════════════
        meal_type = getattr(profile, "meal_type", "any")
        df = _apply_meal_filter(df, meal_type)

        # ══ 5: قائمة الممنوعات الصارمة ════════════════════
        strict_blocked = list(set(
            rules.get("strict_block", []) + rules.get("allergy_blocked", [])
        ))
        has_strict = len(strict_blocked) > 0

        df = _do(
            has_strict and bool(self._ing_col),
            lambda: _filter_ing(df, "_lc_ing", strict_blocked, self._text_has_any),
            lambda: df,
        )

        # ══ 5ب: فلترة الاسم بالممنوعات ════════════════════
        df = _do(
            has_strict and ("Name" in df.columns),
            lambda: _filter_name_pattern(df, self._build_name_pattern(strict_blocked)),
            lambda: df,
        )

        # ══ 6: فلتر GERD على الاسم ════════════════════════
        gerd_on = ("gerd" in profile.conditions) and ("Name" in df.columns)
        gerd_blist = [
            "cocktail", "martini", "mimosa", "margarita", "daiquiri",
            "mojito", "sangria", "citrus", "sour",
        ]
        df = _do(
            gerd_on,
            lambda: _filter_name_contains(df, gerd_blist, escape=True),
            lambda: df,
        )

        # ══ 7: السعرات المستهدفة ══════════════════════════
        base_cal = profile.per_meal_calories
        goal_ok = bool(profile.goal) and (profile.goal in GOAL_VECTORS)
        offset = GOAL_VECTORS.get(_pick(goal_ok, profile.goal, ""), {}).get(
            "target_calorie_offset", 0
        )
        goal_based_target = _pick(goal_ok, max(200, base_cal + offset), base_cal)

        # 🛠️ إصلاح bug حساس طبياً: target_meal_calories كانت تُحسَب من
        # الهدف الغذائي فقط، متجاهلة تماماً وجود حالة "underweight".
        # النتيجة: _calorie_score بالـscorer كانت تُرجِّح الوصفات
        # الأقرب للهدف العادي (مثلاً 500) حتى ضمن نطاق الفلتر الطبي
        # الصارم (Calories>=550) — فيفضّل النظام فعلياً السعرات الأقل
        # (560) على الأعلى (850) لمريض يحتاج أساساً سعرات أعلى لزيادة
        # الوزن، رغم أن كلاهما يحققان الحد الأدنى المسموح. الحل: نقرأ
        # الحد الأدنى الطبي الحقيقي من MEDICAL_RULES['underweight']
        # (مصدر الحقيقة الوحيد، لا رقم مكرَّر يدوياً) ونرفع target_cal
        # إليه + هامش معقول (10%) إذا كان الهدف الأصلي أقل منه.
        is_underweight = "underweight" in profile.conditions
        medical_min_cal = (
            MEDICAL_RULES.get("underweight", {})
            .get("numeric_rules", {})
            .get("Calories", (">=", 0))[1]
        )
        underweight_target = medical_min_cal * 1.10
        target_cal = (
            max(goal_based_target, underweight_target) if is_underweight
            else goal_based_target
        )

        # ══ 8: تقييم Expert System ════════════════════════
        # 🛠️ إصلاح bug رابع عشر: عندما تُفلتر كل الوصفات (df فاضي
        # تماماً، 0 صفوف) — وهذا وارد جداً بقيود طبية متعددة مُركّبة
        # مثل سكري+ضغط+سمنة — فإن df.apply(...) على DataFrame فاضي
        # يرجع DataFrame فاضي بدل Series فاضية (سلوك pandas معروف:
        # لا يمكن تحديد بنية الناتج بدون أي صف لتنفيذ func عليه فعلياً)
        # فيفشل df["_expert_score"] = ... بـ ValueError. الحل: نتجنّب
        # استدعاء apply أساساً عندما df فاضي، ونُعيّن Series فاضية
        # بنوع float مباشرة (يحافظ على نفس البنية والسلوك لاحقاً).
        preferred = rules.get("preferred_ingredients", [])
        df = df.copy()
        is_df_empty = len(df) == 0
        df["_expert_score"] = (
            pd.Series([], dtype="float64", index=df.index) if is_df_empty
            else (df.apply(
                lambda r: score_recipe(
                    r, profile.goal, target_cal, preferred, self._ing_col, meal_type
                ),
                axis=1,
            ) if score else 0.0)
        )

        # ══ 8ب: الترتيب حسب درجة النظام الخبير ═══════════
        # NCF انشال من هون. الشخصنة صارت بـ pipeline.py بعد TOPSIS.
        ncf_active = False
        df["_final_score"] = df["_expert_score"]
        df = df.sort_values("_final_score", ascending=False)
        # 🛠️ نفس إصلاح بَج DataFrame الفاضي (انظر التعليق أعلى عند
        # _expert_score) — explain_recipe معرّضة لنفس الانهيار بالضبط.
        is_df_empty_explain = len(df) == 0
        df["_reason"] = (
            pd.Series([], dtype="object", index=df.index) if is_df_empty_explain
            else (df.apply(lambda r: explain_recipe(r, profile.goal), axis=1)
                  if explain else "")
        )

        # منخلّي _expert_score لأن pipeline.py بيحتاجها للدمج
        df = df.drop(columns=["_final_score"])
        df = df.drop(columns=[c for c in _LC_COL_NAMES
                              if c in df.columns], errors="ignore")

        # ══ 9: التحذيرات ══════════════════════════════════
        warnings = list(rules["conflict_messages"])

        # تحذير غياب نوع الوجبة
        # 🛠️ إصلاح: كان هذا الفحص يبحث عن meal_type حرفياً ("lunch")
        # بدل القيمة المُترجَمة الحقيقية ("MainDish") — فيظهر التحذير
        # دائماً حتى عندما ينجح الفلتر فعلياً (تناقض بين رسالة التحذير
        # ونتيجة الفلترة الفعلية). نستخدم الآن نفس real_meal_value
        # المُستخدَمة بـ _apply_meal_filter لضمان الاتساق.
        real_meal_value = MEAL_TYPE_DATA_MAP.get(meal_type.lower(), meal_type)
        meal_check = _do(
            (meal_type != "any") and ("MealType" in self.df.columns),
            lambda: len(self.df[
                self.df["_lc_meal"].str.contains(
                    real_meal_value.lower(), na=False
                )
            ]),
            lambda: -1,   # -1 يعني "لا فحص" → لا تحذير
        )
        warnings = warnings + _pick(
            meal_check == 0,
            [f"No '{meal_type}' recipes found — showing all meal types."],
            [],
        )

        # تحذير soft_block
        soft_warned = rules.get("soft_block", [])
        has_soft = len(soft_warned) > 0
        ellipsis = _pick(len(soft_warned) > 5, "...", "")
        warnings = warnings + _pick(
            has_soft,
            [f"Caution: not ideal but not blocked: "
             f"{', '.join(soft_warned[:5])}{ellipsis}"],
            [],
        )

        # تحذير قلة النتائج
        warnings = warnings + _pick(
            len(df) < 5,
            [f"Only {len(df)} recipes match all restrictions."],
            [],
        )

        # نمط الأكل الصحي
        no_med = (not profile.conditions) and (not profile.pregnant)
        healthy_style = _do(
            no_med,
            lambda: get_healthy_diet_style(profile),
            lambda: None,
        )

        return {
            "safe_recipes":         df.reset_index(drop=True),
            "total_safe":           len(df),
            "total_original":       len(self.df),
            "filter_rate":          round(len(df) / max(len(self.df), 1) * 100, 1),
            "rules_applied":        rules["numeric_rules"],
            "blocked_list":         strict_blocked[:40],
            "warnings":             warnings,
            "notes":                rules["notes"],
            "healthy_style":        healthy_style,
            "profile_summary":      profile.summary(),
            "target_meal_calories": target_cal,
            "meal_type":            meal_type,
            "ncf_active":           ncf_active,
        }


# ══════════════════════════════════════════════════════════════
# دوال فلترة مساعدة (vectorized — بلا حلقات صريحة)
# ══════════════════════════════════════════════════════════════

def map_safe(raw):
    """تحويل عناصر القائمة لنصوص دون map/comprehension (numpy)."""
    return np.array(raw, dtype=object).astype(str).tolist()


def _join_escaped(terms, word_boundary=False, escape=True):
    """
    ابنِ نمط regex من قائمة مصطلحات بلا comprehension. الفارغ → ''.
    🛠️ إصلاح: أضفنا "s?" اختيارية قبل الحد الأخير \\b، لمطابقة صيغ
    الجمع بأسماء الوصفات (مثل "Scallops" بدل "Scallop") بنفس منطق
    _build_terms_pattern، عبر np.char.add المتجهة (vectorized) بدلاً
    من حلقة، حفاظاً على صفر if/for/while.
    """
    def build():
        arr = np.array(terms, dtype=object).astype(str)
        low = np.char.lower(arr)
        esc = _pick(escape, np.frompyfunc(re.escape, 1, 1)(low).astype(str), low)
        end_token = _pick(word_boundary, r"s?\b", "")
        start_token = _pick(word_boundary, r"\b", "")
        bounded = np.char.add(np.char.add(start_token, esc), end_token)
        return "|".join(bounded.tolist())

    return {True: build, False: (lambda: "")}[len(terms) > 0]()


def _filter_name_contains(df, terms, escape=True, word_boundary=False):
    """استبعد الصفوف التي يحوي اسمها أياً من المصطلحات."""
    def do():
        pattern = _join_escaped(terms, word_boundary=word_boundary, escape=escape)
        mask = df["_lc_name"].str.contains(
            pattern, regex=True, na=False
        )
        return df[~mask]

    return _do("Name" in df.columns, do, lambda: df)


def _filter_name_pattern(df, pattern: str):
    """استبعد بالنمط الجاهز (قد يكون فارغاً → لا فلترة)."""
    def do():
        mask = df["_lc_name"].str.contains(
            pattern, regex=True, na=False
        )
        return df[~mask]

    return _do(len(pattern) > 0, do, lambda: df)


def _filter_ing(df, ing_col, terms, text_has_any):
    """
    استبعد الصفوف التي تحوي مكوّناتها أياً من المصطلحات.
    🛠️ إصلاح أداء: بدل .apply() صف-بصف (يستدعي text_has_any() لكل صف،
    وكانت كل استدعاء تعيد بناء pattern من الصفر — كارثي على 384K+ صف)،
    نبني pattern مرة واحدة هنا، ثم نستخدم str.contains المُسرَّع
    (vectorized) على العمود كاملاً دفعة واحدة. text_has_any لم تُحذف
    من التوقيع لإبقاء التوافق مع استدعاءات أخرى، لكنها غير مستخدمة هنا.
    """
    pattern = _build_terms_pattern(terms)
    mask = _text_matches_pattern_vectorized(df[ing_col], pattern)
    return df[~mask]


def _apply_numeric_rule(df, item):
    """
    طبّق قاعدة رقمية واحدة (col, (op, val)) عبر boolean masking.

    🛠️ إصلاح bug خطير جداً (مكتشَف بمراجعة دقيقة لكل قواعد الدمج):
    كانت is_between تُرجع df بدون أي فلترة إطلاقاً (تخطٍّ كامل
    ومتعمَّد لقاعدة between)، حتى بعد إصلاح rule_builder.py لتمرير
    القاعدة كاملة (op, low, high) بدل قصها. النتيجة: 7 قواعد طبية
    حرجة (مثل "سعرات الحمل+السكري يجب بين 400-550") لم تُطبَّق
    إطلاقاً منذ بداية المشروع. الحل: نضيف عملية "between" فعلية
    لقاموس ops، تتحقق من low<=x<=high. القيم المفقودة (NaN) تُملأ
    بقيمة بعيدة جداً عن أي نطاق واقعي (تضمن استبعاد الصف بأمان،
    بدل تخمين أنها "داخل النطاق" أو "خارجه" اعتباطياً).
    """
    col, rule = item
    valid = (
        (col in df.columns)
        and isinstance(rule, tuple)
        and (len(rule) >= 2)
    )

    def do():
        op, val = rule[0], rule[1]
        is_between = (op == "between")
        high_val = rule[2] if (is_between and len(rule) >= 3) else val

        def apply_op():
            # NaN لا يفترض أن تساوي 0 أو 9999 بسياق between (كلتاهما
            # قد تقع خطأً داخل النطاق لو low=0 أو high>=9999) — نستخدم
            # قيمة سالبة كبيرة بعيدة عن أي نطاق واقعي بدلاً من ذلك.
            fill = (
                -999999 if is_between
                else 9999 if op.startswith("<")
                else 0
            )
            series = df[col].fillna(fill)
            ops = {
                "<=": lambda: series <= val,
                ">=": lambda: series >= val,
                "<":  lambda: series < val,
                ">":  lambda: series > val,
                "between": lambda: (series >= val) & (series <= high_val),
            }
            mask = ops.get(op, lambda: pd.Series([True] * len(df), index=df.index))()
            return df[mask]

        return apply_op()

    return {True: do, False: (lambda: df)}[valid]()


def _apply_meal_filter(df, meal_type: str):
    """
    فلترة نوع الوجبة مع تراجع (fallback) لو لا نتائج.

    🛠️ إصلاح (مكتشَف بالاستخدام الفعلي): عمود MealType بالبيانات
    الحقيقية يحتوي فقط 4 قيم: MainDish, Other, Drink, Breakfast —
    لا توجد قيمة "Lunch" أو "Dinner" حرفياً بالبيانات إطلاقاً. الكود
    السابق كان يبحث عن "lunch"/"dinner" حرفياً، فلا يطابق أي صف أبداً،
    فيتفعّل fallback (يعرض كل الوصفات) دائماً عند اختيار Lunch/Dinner
    — يُفقد الفلتر فعليته بالكامل لهاتين الخيارين. الحل: نترجم خيار
    الواجهة (lunch/dinner) إلى القيمة الحقيقية المطابقة (MainDish)
    عبر MEAL_TYPE_DATA_MAP قبل البحث، مع إبقاء Breakfast كما هي
    (تطابق مباشرة وموجودة أصلاً بالبيانات).
    """
    real_value = MEAL_TYPE_DATA_MAP.get(meal_type.lower(), meal_type)
    active = (meal_type != "any") and ("MealType" in df.columns)

    def do():
        mask = df["_lc_meal"].str.contains(
            real_value.lower(), na=False
        )
        df_meal = df[mask]
        # لو فيه نتائج نأخذها، وإلا نُبقي df الأصلي
        return _pick(len(df_meal) > 0, df_meal, df)

    return {True: do, False: (lambda: df)}[active]()