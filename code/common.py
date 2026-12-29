"""Shared code: the food table, and turning photos into numbers."""
import csv, itertools, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent  # project folder
LISTS = ROOT / "lists"
IMAGES = ROOT / "data" / "images"
MODELS = ROOT / "models"
ALLERGENS = ["قمح", "حليب", "بيض", "مكسرات", "سمسم", "صويا", "سمك", "قشريات"]
NOT_FOOD = "not_food"

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


def foods():
    with open(LISTS / "foods.csv", encoding="utf-8") as f:
        rows = {r["key"]: r for r in csv.DictReader(f)}
    for r in rows.values():
        for col in ("contains", "may_contain"):
            r[col] = [a for a in r[col].split("+") if a]
            bad = set(r[col]) - set(ALLERGENS)
            if bad:
                raise SystemExit(f"lists/foods.csv: unknown allergen in {r['key']}: {bad}")
        r["sources"] = [tuple(s.split(":", 1)) for s in r["sources"].split("|")]
    return rows


class Eye:
    """The eye: a ready Google model that turns a photo into numbers. We do not train it."""

    def __init__(self, name):
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, dtype=self.dtype).to(self.device).eval()

    def look(self, images):
        return self.see(self.processor(images=images, return_tensors="pt")["pixel_values"])

    def see(self, pixels):
        with self.torch.no_grad():
            out = self.model.get_image_features(pixel_values=pixels.to(self.device, self.dtype)).pooler_output.float()
        return self.torch.nn.functional.normalize(out, dim=-1).cpu().numpy()

    def look_files(self, paths):
        """Workers prepare the photos (4 of them) so the GPU never waits.
        Measured: without workers the GPU runs at 14%, with them 94%. More than 4 was slower."""

        def prepare(part):
            return self.processor(images=[open_image(p) for p in part], return_tensors="pt")["pixel_values"]

        parts = [paths[i : i + 64] for i in range(0, len(paths), 64)]
        with ThreadPoolExecutor(4) as pool:
            for i in range(0, len(parts), 32):  # 32 batches at a time, so RAM does not fill up
                for pixels in pool.map(prepare, parts[i : i + 32]):
                    yield self.see(pixels)

    def read(self, texts):
        x = self.tokenizer(
            [t.lower() for t in texts], padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(self.device)
        with self.torch.no_grad():
            out = self.model.get_text_features(**x).pooler_output.float()
        return self.torch.nn.functional.normalize(out, dim=-1).cpu().numpy()


CHECKER = "Falconsai/nsfw_image_detection"  # Apache-2.0 license


class Checker:
    """Catches explicit photos, because the food model does not know them."""

    def __init__(self):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = AutoImageProcessor.from_pretrained(CHECKER)
        model = AutoModelForImageClassification.from_pretrained(CHECKER, dtype=self.dtype)
        self.model = model.to(self.device).eval()
        self.bad = int(self.model.config.label2id["nsfw"])  # stored as a string in the model config

    def look(self, images):
        """For each photo: the probability that it is explicit."""
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
        with self.torch.no_grad():
            logits = self.model(pixel_values=pixels).logits.float()
        return logits.softmax(-1)[:, self.bad].cpu().numpy()


def verdict(score, low, high):
    """"no" below the first limit, "yes" from the second one, "unsure" in between."""
    return "no" if score < low else "yes" if score >= high else "unsure"


def running_model():
    """The version to run: the LENS_MODEL variable, or the newest in models."""
    versions = [int(d.name[1:]) for d in MODELS.glob("v*") if d.name[1:].isdigit()]
    return os.environ.get("LENS_MODEL") or f"v{max(versions, default=1)}"


def open_image(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def probabilities(x, model):
    z = x @ model["coef"].T + model["intercept"]
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def is_food(x, model):
    return x @ model["food_coef"] + model["food_intercept"] > 0


def food_score(x, model):
    """Same equation as is_food, as a number from 0 to 1."""
    return 1 / (1 + np.exp(-(x @ model["food_coef"] + model["food_intercept"])))


# words that do not name a dish
VAGUE = {"اكل", "طعام", "وجبه", "وجبات", "غدا", "غداء", "عشا", "عشاء", "فطور", "سحور", "طبخ", "طبخه",
         "نعمه", "باقي", "بقايا", "زياده", "متنوع", "مشكل"}


def _words(text):
    """Normalise Arabic spelling: no diacritics, one form for alef, ta marbuta and ya."""
    text = re.sub("[\u0640\u064b-\u065f\u0670]", "", text).translate(str.maketrans("أإآةى٠١٢٣٤٥٦٧٨٩", "اااهي0123456789"))
    return re.findall(r"[^\W_]+", text)  # keep digits, or "chicken 65" becomes plain "chicken"


def _bare(word):
    return word[2:] if word.startswith("ال") and len(word) > 3 else word


def _forms(word):
    """The word, and the word without its leading "and" / "the" prefixes."""
    return {word} | {word[len(p):] for p in ("وال", "بال", "ال", "و") if word.startswith(p) and len(word) - len(p) >= 2}


def read_title(text, table):
    """(known | vague | other, keys of the foods written, in order)."""
    names = {
        tuple(map(_bare, _words(name))): key
        for key, row in table.items() if key != NOT_FOOD
        for name in (row["name"], *row["aliases"].split("|")) if _words(name)
    }
    words, keys, i = _words(text), [], 0
    while i < len(words):
        for size in range(min(4, len(words) - i), 0, -1):  # longest first: "cheese cake" before "cake"
            tries = itertools.product(*(_forms(w) for w in words[i : i + size]))
            key = next((names[t] for t in tries if t in names), None)
            if key:
                keys += [key] if key not in keys else []
                i += size
                break
        else:
            i += 1
    if keys:
        return "known", keys
    return ("vague" if not words or any(_forms(w) & VAGUE for w in words) else "other"), []


def warnings_for(candidates, table):
    """Collect the allergens of every likely dish, because a miss here hurts."""
    first = table[candidates[0]]
    contains = list(first["contains"])
    maybe = list(first["may_contain"])
    for key in candidates[1:]:
        maybe += table[key]["contains"] + table[key]["may_contain"]
    return contains, [a for a in ALLERGENS if a in maybe and a not in contains]
