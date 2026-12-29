"""Downloads the photos from every source and sorts them: data/images/<food>/<source>__<id>.jpg
If it stops half way, run it again and it continues."""
import csv, hashlib, io, json, shutil, sys, unicodedata, zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote, unquote

import requests
from PIL import Image

from common import IMAGES, LISTS, ROOT, foods

RAW = ROOT / "data" / "raw"
PER_FOOD = 250  # enough per food; more lets burgers drown out saleeg
SIZE = 448
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/"
Image.MAX_IMAGE_PIXELS = 80_000_000

table = foods()
wanted = defaultdict(list)  # (source, their label) -> our food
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
        return None  # broken file, skip it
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
            raise OSError("download was cut off")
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
        parts = unicodedata.normalize("NFC", path).split("/")  # some of their names use a decomposed hamza
        names = wanted.get(("sa", parts[-2].strip()), []) if len(parts) == 3 else []
        for key in names:
            if count[key] >= PER_FOOD or place(key, "sa", path).exists():
                continue
            # direct download: one of their folders ends with a space, which Windows rejects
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
    """Ready files from Hugging Face, photo and label on the same row."""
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
    """Saudi and Egyptian data. Roboflow needs a login, so download it yourself as COCO JSON into data/raw."""
    from pathlib import Path

    files = [f for d in (RAW, Path.home() / "Downloads") for f in d.glob("*.coco*.zip")]
    if not files:
        print("  no Roboflow files found, skipping")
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
                    if len(labels) != 1:  # two different dishes in one photo, not useful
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
        print(f"source {name} ...", flush=True)
        try:
            SOURCES[name]()
        except Exception as e:
            failed.append(name)
            print(f"  stopped: {type(e).__name__}: {e}")
        print(f"  total so far: {sum(count.values())} photos", flush=True)
    print("\nFoods with few photos, add your own to their folder:")
    for key, row in table.items():
        if count[key] < 60:
            print(f"  {row['name']}: {count[key]}   ->  data/images/{key}/")
            (IMAGES / key).mkdir(parents=True, exist_ok=True)
    if failed:
        raise SystemExit(f"unfinished sources: {failed}. Run the script again.")
