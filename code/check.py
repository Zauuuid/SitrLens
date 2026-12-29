"""فحص سريع بدون تحميل:  python code/check.py"""
import numpy as np

from common import ALLERGENS, NOT_FOOD, foods, probabilities, read_title, warnings_for

t = foods()
assert NOT_FOOD in t and len({r["name"] for r in t.values()}) == len(t), "اسم مكرر"
assert all(not set(r["contains"]) & set(r["may_contain"]) for r in t.values()), "حساسية مكررة في نفس السطر"

assert all(r["english"] for k, r in t.items() if k != NOT_FOOD), "أكلة بدون وصف إنجليزي"

# كل اسم أو اسم ثاني يدل على أكلة وحدة بس
for k, r in t.items():
    for name in (r["name"].split("(")[0], *r["aliases"].split("|")):
        if k != NOT_FOOD and name:
            assert read_title(name, t) == ("known", [k]), f"«{name}» ما يرجع {k}: {read_title(name, t)}"

# لو احتار بين كاري وبقلاوة، لازم يطلع تحذير المكسرات
sure, maybe = warnings_for(["curry", "baklava"], t)
assert sure == [] and {"مكسرات", "حليب"} <= set(maybe)
sure, maybe = warnings_for(["baklava", "curry"], t)
assert sure == ["قمح", "مكسرات"] and "مكسرات" not in maybe

p = probabilities(np.array([[1.0, 0.0]]), {"coef": np.array([[5.0, 0], [0, 5.0]]), "intercept": np.zeros(2)})
assert p.argmax() == 0 and abs(p.sum() - 1) < 1e-6
print("كل شيء تمام،", len(t), "صنف و", len(ALLERGENS), "أنواع حساسية")
