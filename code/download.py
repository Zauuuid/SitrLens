"""يحمّل الصور من كل المصادر ويرتبها: data/images/<الأكلة>/<المصدر>__<رقم>.jpg
لو وقف في النص، شغله مرة ثانية ويكمل من مكانه."""
import csv, hashlib, io, json, shutil, sys, unicodedata, zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote, unquote

import requests
from PIL import Image

from common import IMAGES, LISTS, ROOT, foods

RAW = ROOT / "data" / "raw"
PER_FOOD = 250  # يكفي لكل أكلة، وأكثر من كذا يخلي البرجر يطغى على السليق
SIZE = 448
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/"
Image.MAX_IMAGE_PIXELS = 80_000_000

table = foods()
wanted = defaultdict(list)  # (المصدر، اسم الصنف عندهم) -> الأكلة عندنا
for key, row in table.items():
    for source, label in row["sources"]:
        wanted[source, label].append(key)
count = Counter({k: len(list((IMAGES / k).glob("*.jpg"))) for k in table})
session = requests.Session()


def place(key, source, name):
    return IMAGES / key / f"{source}__{hashlib.md5(name.encode()).hexdigest()[:16]}.jpg"


def decode(data):
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = im.convert("RGB")
    except Exception:
        return None  # ملف خربان، نتجاوزه
    if min(im.size) < 100:
        return None
    im.thumbnail((SIZE, SIZE))
    return im


def save(key, source, name, data):
    path = place(key, source, name)
    if count[key] >= PER_FOOD or path.exists():
        return
    im = decode(data)
    if im is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=90)
    count[key] += 1


def need(source):
    return any(s == source and count[k] < PER_FOOD for (s, _), ks in wanted.items() for k in ks)


def kaggle(source, dataset, folder_of):
    RAW.mkdir(parents=True, exist_ok=True)
    archive = RAW / f"{source}.zip"
    if not archive.exists():
        part = archive.with_suffix(".part")
        with session.get(KAGGLE + dataset, stream=True, timeout=60) as r:
            r.raise_for_status()
            size = int(r.headers["content-length"])
            with open(part, "wb") as f:
                shutil.copyfileobj(r.raw, f, 1 << 20)
        if part.stat().st_size != size:
            raise OSError("التحميل انقطع")
        part.rename(archive)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            for key in wanted.get((source, folder_of(info.filename)), []):
                save(key, source, info.filename, z.read(info))


def arabic101(path):
    p = path.split("/")
    return p[-2] if len(p) > 2 and p[0] == "Arabic Food 101 V3" else None


def hf_files(repo):
    from huggingface_hub import HfApi

    return HfApi().list_repo_files(repo, repo_type="dataset")


def hf_get(repo, path, revision=None):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, path, repo_type="dataset", revision=revision, cache_dir=RAW / "hf")


def saudi():
    repo = "ssalahmari/Saudi_Traditional_Food"

    def one(path):
        parts = unicodedata.normalize("NFC", path).split("/")  # بعض أسمائهم مكتوبة بهمزة مفصولة
        names = wanted.get(("sa", parts[-2].strip()), []) if len(parts) == 3 else []
        for key in names:
            if count[key] >= PER_FOOD or place(key, "sa", path).exists():
                continue
            # تحميل مباشر: عندهم مجلد اسمه ينتهي بمسافة، وويندوز ما يقبله
            got = session.get(f"https://huggingface.co/datasets/{repo}/resolve/main/{quote(path)}", timeout=60)
            got.raise_for_status()
            save(key, "sa", path, got.content)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, hf_files(repo)))


def dates():
    repo, taken = "gfbati/soda", Counter()
    for path in hf_files(repo):
        kind = path.split("/")[0]
        if path.lower().endswith((".jpg", ".jpeg", ".png")) and taken[kind] < 15:
            taken[kind] += 1
            with open(hf_get(repo, path), "rb") as f:
                save("dates", "soda", path, f.read())


def parquet(source, repo, splits):
    """ملفات جاهزة من Hugging Face، الصورة واسمها في نفس السطر."""
    import pyarrow.parquet as pq

    urls = session.get(f"https://datasets-server.huggingface.co/parquet?dataset={repo}", timeout=60).json()
    for item in urls["parquet_files"]:
        if item["split"] not in splits or not need(source):
            continue
        file = pq.ParquetFile(hf_get(repo, unquote(item["url"]).split("refs/convert/parquet/", 1)[1], "refs/convert/parquet"))
        meta = json.loads(file.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]
        for batch in file.iter_batches(64):
            for i, row in enumerate(batch.to_pylist()):
                label = meta["names"][row["label"]] if "names" in meta else row["label"]
                for key in wanted.get((source, label), []):
                    save(key, source, hashlib.md5(row["image"]["bytes"]).hexdigest(), row["image"]["bytes"])


def openimages():
    with open(LISTS / "openimages_index.csv", encoding="utf-8") as f:
        rows = [(key, r) for r in csv.DictReader(f) for key in wanted.get(("oi", r["label"]), [])]

    def one(item):
        key, r = item
        if count[key] >= PER_FOOD or place(key, "oi", r["image_id"]).exists():
            return
        split = {"val": "validation"}.get(r["split"], r["split"])
        for url in (r["thumb_url"], f"https://open-images-dataset.s3.amazonaws.com/{split}/{r['image_id']}.jpg"):
            try:
                got = session.get(url, timeout=20) if url else None
            except requests.RequestException:
                continue
            if got is not None and got.ok and got.headers.get("content-type", "").startswith("image"):
                return save(key, "oi", r["image_id"], got.content)

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(one, rows))


def roboflow():
    """داتا سعودية ومصرية. موقعهم يطلب تسجيل دخول، فلازم تحمل الملف بيدك بصيغة COCO JSON (الشرح في README)."""
    from pathlib import Path

    files = [f for d in (RAW, Path.home() / "Downloads") for f in d.glob("*.coco*.zip")]
    if not files:
        print("  ما لقيت ملفات Roboflow، نتجاوزها")
    for file in files:
        with zipfile.ZipFile(file) as z:
            for note in (n for n in z.namelist() if n.endswith("_annotations.coco.json")):
                info = json.loads(z.read(note))
                names = {c["id"]: c["name"] for c in info["categories"]}
                inside = defaultdict(set)
                for a in info["annotations"]:
                    inside[a["image_id"]].add(names[a["category_id"]])
                for image in info["images"]:
                    labels = inside[image["id"]]
                    if len(labels) != 1:  # صحنين مختلفين في صورة وحدة، ما تفيدنا
                        continue
                    for key in wanted.get(("rf", labels.pop()), []):
                        path = place(key, "rf", image["file_name"])
                        im = None if path.exists() else decode(z.read(note.rsplit("/", 1)[0] + "/" + image["file_name"]))
                        if im is not None:
                            path.parent.mkdir(parents=True, exist_ok=True)
                            im.save(path, quality=90)
                            count[key] += 1


SOURCES = {
    "sa": saudi,
    "a101": lambda: kaggle("a101", "araraltawil/arabic-food-101", arabic101),
    "soda": dates,
    "in": lambda: parquet("in", "SohlHealth/enhanced-indian-food-classification", {"train"}),
    "oi": openimages,
    "rf": roboflow,
}

if __name__ == "__main__":
    failed = []
    for name in sys.argv[1:] or SOURCES:
        print(f"المصدر {name} ...", flush=True)
        try:
            SOURCES[name]()
        except Exception as e:
            failed.append(name)
            print(f"  وقف: {type(e).__name__}: {e}")
        print(f"  المجموع الآن {sum(count.values())} صورة", flush=True)
    print("\nأكلات صورها قليلة، صوّرها أنت وحطها في مجلدها:")
    for key, row in table.items():
        if count[key] < 60:
            print(f"  {row['name']}: {count[key]}   ->  data/images/{key}/")
            (IMAGES / key).mkdir(parents=True, exist_ok=True)
    if failed:
        raise SystemExit(f"مصادر ما كملت: {failed}. شغل السكربت مرة ثانية.")
