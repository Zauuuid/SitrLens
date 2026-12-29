"""Trains on data/images and saves a new version in models/v1, v2, ...
Every run is its own version. It never deletes or edits older ones.

python code/train.py
python code/train.py --without a101     train without one source
python code/train.py --watch            only watch, saves nothing
"""
import argparse, csv, json, os, shutil, sys, time
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from common import IMAGES, MODELS, NOT_FOOD, ROOT, Eye, foods, is_food, probabilities, running_model

ap = argparse.ArgumentParser()
ap.add_argument("--eye", default="google/siglip2-base-patch16-224")
ap.add_argument("--without", nargs="*", default=[], help="sources to leave out: a101 oi ...")
ap.add_argument("--watch", action="store_true", help="watch the training slowly, save nothing")
ap.add_argument("--min-images", type=int, default=30)
args = ap.parse_args()
table = foods()
GPU = "cuda" if torch.cuda.is_available() else "cpu"


def numbers(paths):
    """Turn every photo into numbers once, and cache them for next time."""
    cache = ROOT / "data" / f"numbers_{args.eye.split('/')[-1]}.npz"
    known = {}
    if cache.exists():
        with np.load(cache) as z:
            known = dict(zip(z["name"].tolist(), z["x"]))
    names = [f"{p.parent.name}/{p.name}|{p.stat().st_size}" for p in paths]
    todo = [i for i, n in enumerate(names) if n not in known]
    if todo:
        done, start = 0, time.time()
        for xs in Eye(args.eye).look_files([paths[i] for i in todo]):
            for i, x in zip(todo[done : done + len(xs)], xs):
                known[names[i]] = x
            done += len(xs)
            full = done * 30 // len(todo)
            print(f"\rreading photos {'#' * full}{'.' * (30 - full)} {done}/{len(todo)}  {done / (time.time() - start):.0f}/s", end="", flush=True)
        print()
        np.savez(cache, name=np.array(list(known)), x=np.stack(list(known.values())))
    return np.stack([known[n] for n in names]).astype(np.float32)


def drop_copies(x, y, limit=0.97):
    """Duplicate photos cheat the test. Keep one; if the copies have two labels drop them all."""
    X = torch.tensor(x, device=GPU)
    twins = defaultdict(list)
    for s in range(0, len(y), 2048):
        for i, j in (X[s : s + 2048] @ X.T > limit).nonzero().tolist():
            if j >= i + s:
                twins[i + s].append(j)
    keep = np.ones(len(y), bool)
    for i in range(len(y)):
        if keep[i]:
            same = np.array(twins[i])
            keep[same[1:]] = False
            if len(set(y[same])) > 1:
                keep[i] = False
    return keep


# Weight of the text description of a dish against its photos, found by testing on an unseen source:
# 34% to 43% without text, about 70% with it. Photos alone make it memorise a website's style.
TEXT = 100
ROUNDS = 200  # upper bound, stops earlier when it stops improving
TEXT_ONLY_BONUS = 3  # for foods with no photos


def fit(x, y, text, watch=None):
    """Trains on the GPU. x, y: food photos. text: the description of every food, with or without photos."""
    names, target = np.unique(y, return_inverse=True)
    X, Y = torch.tensor(x, device=GPU), torch.tensor(target, device=GPU)
    size = torch.bincount(Y).float()
    weight = len(Y) / (len(names) * size)  # a food with few photos matters just as much
    W = torch.zeros(X.shape[1], len(names), device=GPU, requires_grad=True)
    B = torch.zeros(len(names), device=GPU, requires_grad=True)
    step = torch.optim.LBFGS([W, B], max_iter=1, max_eval=25, history_size=20, line_search_fn="strong_wolfe")

    def loss():
        step.zero_grad()
        wrong = torch.nn.functional.cross_entropy(X @ W + B, Y, weight=weight, reduction="sum") + 0.5 * (W**2).sum()
        wrong.backward()
        return wrong

    def snapshot():
        w, b = W.detach().cpu().numpy().T, B.detach().cpu().numpy()
        coef = {k: TEXT * v for k, v in text.items()}
        bias = dict.fromkeys(text, TEXT_ONLY_BONUS)
        for k, wk, bk in zip(names, w - w.mean(0), b - b.mean()):
            coef[k], bias[k] = coef[k] + wk, bk
        return {
            "classes": np.array(list(coef)),
            "coef": np.stack(list(coef.values())).astype(np.float32),
            "intercept": np.array(list(bias.values()), np.float32),
        }

    before = float("inf")
    for turn in range(ROUNDS):
        error = float(step.step(loss).detach()) / len(Y)
        if watch:
            watch(turn + 1, error, snapshot())
        if turn > 20 and before - error < 1e-5:  # the first steps are small, do not be fooled
            break
        before = error
    return snapshot()


def live(x, y):
    """Draws the training live: one line per food, the bar is how many test photos it got right."""
    show = [k for k in ("kabsa", "jareesh", "mandi", "haneeth", "margoog", "saleeg", "shawarma", "curry", "karak", "arabic_coffee") if (y == k).any()]
    bar = lambda v: "#" * round(v * 30) + "." * (30 - round(v * 30))

    def draw(turn, error, model):
        if not sys.stdout.isatty():
            return
        hit = judge(model, x, y)[1]
        lines = [f"round {turn:>3}   error {error:.3f}   GPU {torch.cuda.memory_allocated() / 1e6:.0f} MB", f"{'ALL FOODS':<14} {bar(hit.mean())} {hit.mean():6.1%}"]
        lines += [f"{k:<14} {bar(hit[y == k].mean())} {hit[y == k].mean():6.1%}" for k in show]
        print(("" if turn == 1 else f"\x1b[{len(lines)}A") + "\n".join("\x1b[2K" + s for s in lines), flush=True)
        time.sleep(0.5 if args.watch else 0.12)  # the GPU is faster than the eye, slow down so you can watch

    return draw


def judge(model, x, y):
    p = probabilities(x, model)
    order = np.argsort(-p, axis=1)
    names = model["classes"][order[:, :3]]
    return names[:, 0], names[:, 0] == y, (names == y[:, None]).any(1), p.max(1)


paths, labels = [], []
for key in table:
    found = [p for p in sorted((IMAGES / key).glob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    found = [p for p in found if p.name.split("__")[0] not in args.without]
    if len(found) >= args.min_images:
        paths += found
        labels += [key] * len(found)
    elif key != NOT_FOOD:
        print(f"  {table[key]['name']}: {len(found)} photos, relying on the description")
if len(set(labels)) < 2:
    raise SystemExit("not enough photos. Run code/download.py first.")

print(f"photos: {len(paths)}, classes: {len(set(labels))}")
x, y, paths = numbers(paths), np.array(labels), np.array(paths)
keep = drop_copies(x, y)
print(f"duplicates removed: {(~keep).sum()}")
x, y, paths = x[keep], y[keep], paths[keep]
few = [k for k, n in Counter(y).items() if n < 10]
if few:
    ok = ~np.isin(y, few)
    x, y, paths = x[ok], y[ok], paths[ok]
eye = Eye(args.eye)
known = [k for k in table if k != NOT_FOOD]
text = sum(eye.read([f + table[k]["english"] for k in known]) for f in ("This is a photo of ", "a close-up food photo of "))
text = dict(zip(known, text / np.linalg.norm(text, axis=1, keepdims=True)))

# 20% test set, the model never sees it
learn, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=7)
# what the running version never saw, the new one must not see either: the old exam stays fair
current = MODELS / running_model()
held = np.zeros(len(y), bool)
if (current / "used_images.csv").exists():
    with open(current / "used_images.csv", encoding="utf-8") as f:
        unseen = {r["image"] for r in csv.DictReader(f) if r["part"] == "test"}
    held = np.array([f"{p.parent.name}/{p.name}" in unseen for p in paths], bool)
learn, test = learn[~held[learn]], np.union1d(test, np.flatnonzero(held))
source = np.array([p.name.split("__")[0] for p in paths])
food = y != NOT_FOOD

print("training ...", flush=True)
learn_food = learn[food[learn]]
os.system("")  # enables the animation in the Windows console
model = fit(x[learn_food], y[learn_food], text, live(x[test[food[test]]], y[test[food[test]]]))
if args.watch:
    raise SystemExit("done watching, nothing was saved.")

# the hard test: hide a whole source from training and examine on it. Closer to real life
print("hard test ...", flush=True)
hard = []
for s in np.unique(source):
    both = [k for k in np.unique(y[food]) if min((source[y == k] == s).sum(), (source[y == k] != s).sum()) >= 25]
    hide = (source == s) & np.isin(y, both)
    if hide.any():
        hard.append(judge(fit(x[food & ~hide], y[food & ~hide], text), x[hide], y[hide])[1:])
hard_hit, hard_hit3, hard_sure = (np.concatenate(v) for v in zip(*hard)) if hard else (np.zeros(0),) * 3
# lowest confidence we accept: above it the model is right 9 times in 10, even on the hard test
threshold = next(
    (t for t in np.arange(0.1, 0.96, 0.05) if (hard_sure > t).any() and hard_hit[hard_sure > t].mean() >= 0.9), 0.95
)

if food.all():
    raise SystemExit("no 'not food' photos. Run: python code/download.py oi")
gate = LogisticRegression(C=10, max_iter=2000, class_weight="balanced").fit(x[learn], food[learn])
model |= {"food_coef": gate.coef_[0].astype(np.float32), "food_intercept": gate.intercept_.astype(np.float32)}

says_food = is_food(x[test], model)
right_food, right_not = says_food[food[test]], ~says_food[~food[test]]
test = test[food[test]]
truth = y[test]
guess, hit, hit3, sure = judge(model, x[test], truth)
confident = sure >= threshold

report = {
    "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
    "eye": args.eye,
    "without": args.without,
    "train_photos": len(learn),
    "test_photos": len(y) - len(learn),
    "foods": len(known),
    "description_only": len(set(known) - set(y)),
    "similar_top1": round(float(hit.mean()), 3),
    "similar_top3": round(float(hit3.mean()), 3),
    "unseen_source_top1": round(float(hard_hit.mean()), 3) if len(hard_hit) else None,
    "unseen_source_top3": round(float(hard_hit3.mean()), 3) if len(hard_hit) else None,
    "food_recognised": round(float(right_food.mean()), 3),
    "not_food_recognised": round(float(right_not.mean()), 3),
    "min_confidence": round(float(threshold), 2),
    "confident_rate": round(float(confident.mean()), 3),
    "unseen_confident_rate": round(float((hard_sure >= threshold).mean()), 3) if len(hard_hit) else None,
    "unseen_right_when_confident": round(float(hard_hit[hard_sure >= threshold].mean()), 3) if len(hard_hit) else None,
}
by_group, by_food = defaultdict(list), defaultdict(list)
for t, h in zip(truth, hit):
    by_group[table[t]["group"]].append(h)
    by_food[t].append(h)
report["by_group"] = {g: round(float(np.mean(v)), 2) for g, v in by_group.items()}
report["weakest_15"] = {
    k: round(float(np.mean(v)), 2) for k, v in sorted(by_food.items(), key=lambda kv: np.mean(kv[1]))[:15]
}
mixed = Counter((str(t), str(g)) for t, g in zip(truth, guess) if t != g)
report["confused"] = [f"{a} -> {b}: {n}" for (a, b), n in mixed.most_common(15)]

MODELS.mkdir(exist_ok=True)
old = [int(d.name[1:]) for d in MODELS.iterdir() if d.name[1:].isdigit()]
out = MODELS / f"v{max(old, default=0) + 1}"
out.mkdir()
np.savez(out / "model.npz", eye=args.eye, threshold=threshold, **model)
(out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
in_test = set(range(len(y))) - set(learn.tolist())
with open(out / "used_images.csv", "w", encoding="utf-8", newline="") as f:
    csv.writer(f).writerows([("image", "part"), *((f"{q.parent.name}/{q.name}", "test" if i in in_test else "train") for i, q in enumerate(paths))])
(out / "mistakes").mkdir()
wrong = np.flatnonzero(~hit)
for i in wrong[np.argsort(-sure[wrong])][:80]:
    shutil.copy(paths[test[i]], out / "mistakes" / f"{sure[i]:.2f} {truth[i]} as {guess[i]} {paths[test[i]].name}")

print(json.dumps(report, ensure_ascii=False, indent=2))
print(f"\nsaved to {out}. Next: code/limits.py {out.name}")
