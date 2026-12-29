"""Try a photo:  python code/try.py photo.jpg
A given version:  python code/try.py photo.jpg --model v1"""
import argparse

import numpy as np

from common import ALLERGENS, MODELS, Eye, foods, is_food, open_image, probabilities, warnings_for

EN = dict(zip(ALLERGENS, ["wheat", "milk", "egg", "nuts", "sesame", "soy", "fish", "shellfish"]))

ap = argparse.ArgumentParser()
ap.add_argument("photos", nargs="+")
ap.add_argument("--model", help="v1, v2, ... (default: newest)")
args = ap.parse_args()

versions = sorted((d for d in MODELS.glob("v*") if d.name[1:].isdigit()), key=lambda d: int(d.name[1:]))
if not versions:
    raise SystemExit("no model. Run code/train.py first.")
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
        print("  not food")
        continue
    likely = [(k, p[i]) for k, i in zip(keys, top) if i == top[0] or p[i] >= 0.1]
    sure = p[top[0]] >= model["threshold"]
    print("  food" if sure else "  food, but not sure of the name")
    print("  dish:", ", ".join(f"{k.replace('_', ' ')} ({table[k]['name']}) {v:.0%}" for k, v in likely))
    contains, maybe = warnings_for([k for k, _ in likely], table)
    print("  usually contains:", ", ".join(EN[a] for a in contains) or "unknown")
    print("  may contain:", ", ".join(EN[a] for a in maybe) or "unknown")
    print("  note: a guess from the dish name. Ask whoever made it.")
