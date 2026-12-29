"""جرب صورة:  python code/try.py photo.jpg
نسخة معينة:  python code/try.py photo.jpg --model v1"""
import argparse

import numpy as np

from common import MODELS, Eye, foods, is_food, open_image, probabilities, warnings_for

ap = argparse.ArgumentParser()
ap.add_argument("photos", nargs="+")
ap.add_argument("--model", help="v1 أو v2 ... والافتراضي آخر نسخة")
args = ap.parse_args()

versions = sorted((d for d in MODELS.glob("v*") if d.name[1:].isdigit()), key=lambda d: int(d.name[1:]))
if not versions:
    raise SystemExit("ما فيه موديل. شغل code/train.py أول.")
folder = MODELS / args.model if args.model else versions[-1]
with np.load(folder / "model.npz") as z:
    model = {k: z[k] for k in z.files}
table, eye = foods(), Eye(str(model["eye"]))

for photo in args.photos:
    x = eye.look([open_image(photo)])
    p = probabilities(x, model)[0]
    top = np.argsort(-p)[:3]
    keys = [str(model["classes"][i]) for i in top]
    print(f"\n{photo}   ({folder.name})")
    if not is_food(x, model)[0]:
        print("  مو أكل")
        continue
    likely = [(k, p[i]) for k, i in zip(keys, top) if i == top[0] or p[i] >= 0.1]
    sure = p[top[0]] >= model["threshold"]
    print("  أكل" if sure else "  أكل، بس مو متأكد من اسمه. اسأل صاحبه")
    print("  الاسم:", "، ".join(f"{table[k]['name']} {v:.0%}" for k, v in likely))
    contains, maybe = warnings_for([k for k, _ in likely], table)
    print("  غالباً فيه:", "، ".join(contains) or "ما نعرف")
    print("  ممكن فيه:", "، ".join(maybe) or "ما نعرف")
    print("  تنبيه: هذا تخمين من اسم الطبق. لازم صاحب الأكل يأكد.")
