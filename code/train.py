"""يدرب الموديل على data/images ويحفظ نسخة جديدة في models/v1, v2, ...
كل تدريب نسخة لوحده. ما يمسح ولا يعدل النسخ القديمة.

python code/train.py
python code/train.py --without a101     تدريب بدون مصدر معين
python code/train.py --watch              تتفرج بس، وما يحفظ نسخة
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
ap.add_argument("--without", nargs="*", default=[], help="مصادر ما نبغاها: a101 oi ...")
ap.add_argument("--watch", action="store_true", help="تتفرج على التدريب بشويش، وما يحفظ نسخة")
ap.add_argument("--min-images", type=int, default=30)
args = ap.parse_args()
table = foods()
GPU = "cuda" if torch.cuda.is_available() else "cpu"


def numbers(paths):
    """نحول كل صورة إلى أرقام مرة وحدة، ونحفظها عشان المرة الجاية أسرع."""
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
    """الصور المكررة تغش الاختبار. نخلي وحدة، ولو المكرر له اسمين نحذف الكل."""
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


# وزن وصف الطبق بالكلام مقابل الصور. الأرقام طلعت من تجربة على صور من مصدر ثاني:
# بدون وصف 34% إلى 43%، ومع الوصف حوالي 70%. الصور لحالها تخليه يحفظ ستايل الموقع.
TEXT = 100
ROUNDS = 200  # أقصى حد، ويوقف قبله إذا ما عاد يتحسن
TEXT_ONLY_BONUS = 3  # للأكلات اللي ما عندنا لها صور


def fit(x, y, text, watch=None):
    """يتدرب على كرت الشاشة. x, y: صور الأكل. text: وصف كل الأكلات، حتى اللي بدون صور."""
    names, target = np.unique(y, return_inverse=True)
    X, Y = torch.tensor(x, device=GPU), torch.tensor(target, device=GPU)
    size = torch.bincount(Y).float()
    weight = len(Y) / (len(names) * size)  # الأكلة اللي صورها قليلة لها نفس الأهمية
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
        if turn > 20 and before - error < 1e-5:  # أول الخطوات صغيرة، لا ننخدع فيها
            break
        before = error
    return snapshot()


def live(x, y):
    """يرسم التدريب وهو يتحرك: كل سطر أكلة، والشريط كم صورة اختبار عرفها صح."""
    show = [k for k in ("kabsa", "jareesh", "mandi", "haneeth", "margoog", "saleeg", "shawarma", "curry", "karak", "arabic_coffee") if (y == k).any()]
    bar = lambda v: "#" * round(v * 30) + "." * (30 - round(v * 30))

    def draw(turn, error, model):
        if not sys.stdout.isatty():
            return
        hit = judge(model, x, y)[1]
        lines = [f"round {turn:>3}   error {error:.3f}   GPU {torch.cuda.memory_allocated() / 1e6:.0f} MB", f"{'ALL FOODS':<14} {bar(hit.mean())} {hit.mean():6.1%}"]
        lines += [f"{k:<14} {bar(hit[y == k].mean())} {hit[y == k].mean():6.1%}" for k in show]
        print(("" if turn == 1 else f"\x1b[{len(lines)}A") + "\n".join("\x1b[2K" + s for s in lines), flush=True)
        time.sleep(0.5 if args.watch else 0.12)  # الكرت أسرع من العين، نهديه شوي عشان تشوفه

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
        print(f"  {table[key]['name']}: {len(found)} صورة، نعتمد على الوصف")
if len(set(labels)) < 2:
    raise SystemExit("ما فيه صور كافية. شغل code/download.py أول.")

print(f"الصور: {len(paths)}، الأصناف: {len(set(labels))}")
x, y, paths = numbers(paths), np.array(labels), np.array(paths)
keep = drop_copies(x, y)
print(f"حذفنا المكرر: {(~keep).sum()}")
x, y, paths = x[keep], y[keep], paths[keep]
few = [k for k, n in Counter(y).items() if n < 10]
if few:
    ok = ~np.isin(y, few)
    x, y, paths = x[ok], y[ok], paths[ok]
eye = Eye(args.eye)
known = [k for k in table if k != NOT_FOOD]
text = sum(eye.read([f + table[k]["english"] for k in known]) for f in ("This is a photo of ", "a close-up food photo of "))
text = dict(zip(known, text / np.linalg.norm(text, axis=1, keepdims=True)))

# 20% اختبار، الموديل ما يشوفها أبداً
learn, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=7)
# اللي ما شافته النسخة الشغالة ما تشوفه الجديدة: كذا الامتحان القديم ثابت والمقارنة عادلة
current = MODELS / running_model()
held = np.zeros(len(y), bool)
if (current / "used_images.csv").exists():
    with open(current / "used_images.csv", encoding="utf-8") as f:
        unseen = {r["image"] for r in csv.DictReader(f) if r["part"] == "test"}
    held = np.array([f"{p.parent.name}/{p.name}" in unseen for p in paths], bool)
learn, test = learn[~held[learn]], np.union1d(test, np.flatnonzero(held))
source = np.array([p.name.split("__")[0] for p in paths])
food = y != NOT_FOOD

print("ندرب ...", flush=True)
learn_food = learn[food[learn]]
os.system("")  # يشغل الحركة في شاشة ويندوز السوداء
model = fit(x[learn_food], y[learn_food], text, live(x[test[food[test]]], y[test[food[test]]]))
if args.watch:
    raise SystemExit("خلصنا الفرجة، ما انحفظ شي.")

# الاختبار الصعب: نخفي مصدر كامل من التدريب ونمتحنه فيه. هذا أقرب للواقع
print("الاختبار الصعب ...", flush=True)
hard = []
for s in np.unique(source):
    both = [k for k in np.unique(y[food]) if min((source[y == k] == s).sum(), (source[y == k] != s).sum()) >= 25]
    hide = (source == s) & np.isin(y, both)
    if hide.any():
        hard.append(judge(fit(x[food & ~hide], y[food & ~hide], text), x[hide], y[hide])[1:])
hard_hit, hard_hit3, hard_sure = (np.concatenate(v) for v in zip(*hard)) if hard else (np.zeros(0),) * 3
# أقل ثقة نقبلها: فوقها يكون صح 9 مرات من 10 حتى في الاختبار الصعب
threshold = next(
    (t for t in np.arange(0.1, 0.96, 0.05) if (hard_sure > t).any() and hard_hit[hard_sure > t].mean() >= 0.9), 0.95
)

if food.all():
    raise SystemExit("ما فيه صور 'مو أكل'. شغل: python code/download.py oi")
gate = LogisticRegression(C=10, max_iter=2000, class_weight="balanced").fit(x[learn], food[learn])
model |= {"food_coef": gate.coef_[0].astype(np.float32), "food_intercept": gate.intercept_.astype(np.float32)}

says_food = is_food(x[test], model)
right_food, right_not = says_food[food[test]], ~says_food[~food[test]]
test = test[food[test]]
truth = y[test]
guess, hit, hit3, sure = judge(model, x[test], truth)
confident = sure >= threshold

report = {
    "تاريخ": datetime.now().strftime("%Y-%m-%d %H:%M"),
    "العين": args.eye,
    "بدون": args.without,
    "صور التدريب": len(learn),
    "صور الاختبار": len(y) - len(learn),
    "عدد الأكلات": len(known),
    "منها بالوصف فقط": len(set(known) - set(y)),
    "صور تشبه التدريب: صح من أول مرة": round(float(hit.mean()), 3),
    "صور تشبه التدريب: ضمن أول 3": round(float(hit3.mean()), 3),
    "صور من مصدر ثاني: صح من أول مرة": round(float(hard_hit.mean()), 3) if len(hard_hit) else None,
    "صور من مصدر ثاني: ضمن أول 3": round(float(hard_hit3.mean()), 3) if len(hard_hit) else None,
    "يعرف إنه أكل": round(float(right_food.mean()), 3),
    "يعرف إنه مو أكل": round(float(right_not.mean()), 3),
    "أقل ثقة نقبلها": round(float(threshold), 2),
    "كم مرة يكون واثق": round(float(confident.mean()), 3),
    "كم مرة يكون واثق (مصدر ثاني)": round(float((hard_sure >= threshold).mean()), 3) if len(hard_hit) else None,
    "صح لما يكون واثق (مصدر ثاني)": round(float(hard_hit[hard_sure >= threshold].mean()), 3) if len(hard_hit) else None,
}
by_group, by_food = defaultdict(list), defaultdict(list)
for t, h in zip(truth, hit):
    by_group[table[t]["group"]].append(h)
    by_food[t].append(h)
report["حسب النوع"] = {g: round(float(np.mean(v)), 2) for g, v in by_group.items()}
report["أضعف 15"] = {
    table[k]["name"]: round(float(np.mean(v)), 2) for k, v in sorted(by_food.items(), key=lambda kv: np.mean(kv[1]))[:15]
}
mixed = Counter((table[t]["name"], table[g]["name"]) for t, g in zip(truth, guess) if t != g)
report["يخلط بينهم"] = [f"{a} -> {b}: {n}" for (a, b), n in mixed.most_common(15)]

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
    shutil.copy(paths[test[i]], out / "mistakes" / f"{sure[i]:.2f} {truth[i]} صار {guess[i]} {paths[test[i]].name}")

print(json.dumps(report, ensure_ascii=False, indent=2))
print(f"\nانحفظ في {out}. بعدها: code/limits.py {out.name}")
