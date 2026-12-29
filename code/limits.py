"""يحسب حدود «محتار» و«فاضح» من صور الاختبار، ويكتب models/<نسخة>/limits.json
    python code/limits.py v2"""
import csv, json, random, sys

import numpy as np

from common import IMAGES, MODELS, NOT_FOOD, Checker, food_score, open_image, running_model, verdict

MAX_UNSURE, MAX_LOST = 0.02, 0.005  # من صور الأكل: «محتار» أقل من 2%، و«مو أكل» أقل من 0.5%
LOW_CAP, HIGH_CAP = 0.5, 0.9  # فوقها ما ينمسك «مو أكل» زيادة (قسناه)، بس ينظلم أكل أكثر
REVIEW, REJECT = 0.5, 0.95  # نبدأ منها للفاضح، ونرفعها بس لو الإنذار الغلط زاد
MAX_REVIEW = 0.01


def test_photos(version):
    with open(MODELS / version / "used_images.csv", encoding="utf-8") as f:
        return [r["image"] for r in csv.DictReader(f) if r["part"] == "test"]


def food_limits(version, names):
    """أعلى حدين ما يتعدون النسبتين ولا السقف."""
    with np.load(MODELS / version / "model.npz") as z:
        model = {k: z[k] for k in z.files}
    with np.load(IMAGES.parent / f"numbers_{str(model['eye']).split('/')[-1]}.npz") as z:
        known = dict(zip(z["name"].tolist(), z["x"]))
    x = np.stack([known[f"{n}|{(IMAGES / n).stat().st_size}"] for n in names]).astype(np.float32)
    score = food_score(x, model)
    food = np.array([not n.startswith(NOT_FOOD + "/") for n in names])
    ranked = np.sort(score[food])
    low = min(LOW_CAP, float(ranked[int(len(ranked) * MAX_LOST) - 1]))
    high = min(HIGH_CAP, float(ranked[int(len(ranked) * (MAX_LOST + MAX_UNSURE)) - 1]))
    for kind, part in (("food", score[food]), ("not food", score[~food])):
        counts = {v: sum(verdict(s, low, high) == v for s in part) for v in ("yes", "unsure", "no")}
        print(f"  {version} {kind}: {len(part)} photos ->", counts)
    return low, high


def unsafe_limits():
    """صور أكل و«مو أكل» بس: ما ننزل صور فاضحة. يقيس الإنذار الغلط، مو كم يصيد.
    موديل الفحص ما تدرب على صورنا، فكلها تنفع اختبار."""
    random.seed(0)
    photos = sorted(f"{q.parent.name}/{q.name}" for q in IMAGES.glob("*/*") if q.suffix.lower() in (".jpg", ".jpeg", ".png"))
    food = [n for n in photos if not n.startswith(NOT_FOOD + "/")]
    sample = random.sample(food, min(2000, len(food))) + [n for n in photos if n.startswith(NOT_FOOD + "/")][:500]
    checker = Checker()
    p = np.concatenate([
        checker.look([open_image(IMAGES / n) for n in sample[i : i + 32]]) for i in range(0, len(sample), 32)
    ])
    review, reject = REVIEW, max(REJECT, float(p.max()) + 0.001)  # الرفض الغلط لازم صفر
    if np.mean(p >= review) >= MAX_REVIEW:
        review = float(np.quantile(p, 1 - MAX_REVIEW)) + 0.001
    not_food = sum(n.startswith(NOT_FOOD + "/") for n in sample)
    print(f"  unsafe: {len(sample) - not_food} food + {not_food} not food, highest {p.max():.4f}, "
          f"review >= {review:.3f}: {(p >= review).sum()} photos, reject >= {reject:.3f}: {(p >= reject).sum()}")
    if reject > 1:
        print("  WARNING: a safe photo scored ~1.0, so nothing gets auto-rejected")
    return review, reject


if __name__ == "__main__":
    versions = sys.argv[1:] or [running_model()]
    review, reject = unsafe_limits()
    for version in versions:
        low, high = food_limits(version, test_photos(version))
        limits = {"food_low": low, "food_high": high, "unsafe_review": review, "unsafe_reject": reject}
        (MODELS / version / "limits.json").write_text(json.dumps(limits, indent=2), encoding="utf-8")
        print(f"{version}:", {k: round(v, 4) for k, v in limits.items()})
