"""خدمة الموديل: تعطي معلومات بس، والقرار عند اللي يسألها. ما تحفظ صورة، وما تكتب نص أحد في اللوق.
التشغيل:  python -m uvicorn api:app --app-dir code --host 127.0.0.1 --port 8077"""
import json, os, secrets, threading
from contextlib import asynccontextmanager

from common import ALLERGENS, MODELS, Checker, Eye, food_score, foods, probabilities, read_title, running_model, verdict, warnings_for

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps
from starlette.formparsers import MultiPartParser

KEY = os.environ.get("LENS_API_KEY", "")
VERSION = running_model()
MAX_PHOTO, MAX_TOTAL = 5 << 20, 8 << 20
MAX_BODY = MAX_TOTAL + (1 << 20)  # الصور مع النص وترويسات الأجزاء
MAX_PIXELS = 64_000_000  # صور الآيفون 48 ميجابكسل
MultiPartParser.spool_max_size = MAX_BODY  # الصور تبقى في الذاكرة، ما تنكتب على القرص

M, lock = {}, threading.Lock()


class Guard:
    """المفتاح والحجم ينفحصون قبل ما نقرأ الطلب."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] == "/health":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        if not secrets.compare_digest(headers.get(b"authorization", b""), f"Bearer {KEY}".encode()):
            return await JSONResponse({"detail": "unauthorized"}, 401)(scope, receive, send)
        length = headers.get(b"content-length", b"0")
        if not length.isdigit() or int(length) > MAX_BODY:
            return await JSONResponse({"detail": "too large"}, 413)(scope, receive, send)
        seen = 0

        async def limited():  # طلب بدون content-length ينقطع هنا
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > MAX_BODY:
                raise HTTPException(413, "too large")
            return message

        await self.app(scope, limited, send)


@asynccontextmanager
async def lifespan(app):
    if not KEY:
        raise RuntimeError("متغير البيئة LENS_API_KEY ناقص")
    M["table"] = foods()
    limits = MODELS / VERSION / "limits.json"
    if not limits.exists():
        raise RuntimeError(f"ناقص {limits}: شغل code/limits.py {VERSION}")
    M["limits"] = json.loads(limits.read_text(encoding="utf-8"))
    with np.load(MODELS / VERSION / "model.npz") as z:
        M["model"] = {k: z[k] for k in z.files}
    M["eye"] = Eye(str(M["model"]["eye"]))
    M["checker"] = Checker()
    for model in (M["eye"], M["checker"]):
        model.look([Image.new("RGB", (224, 224))])  # أول مرة بطيئة، نسويها قبل أول طلب
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(Guard)


def read_photo(upload):
    if upload.size > MAX_PHOTO:
        raise HTTPException(413, "photo too large")
    try:
        with Image.open(upload.file, formats=["JPEG"]) as im:
            if im.width * im.height > MAX_PIXELS:
                raise ValueError("too many pixels")
            im.draft("RGB", (672, 672))  # الصور الكبيرة تنفك مصغرة: الموديلين يشوفون 224 بس، والنتيجة نفسها
            return ImageOps.exif_transpose(im).convert("RGB")
    except Exception:  # أي صورة ما تنقرأ = 422، والخدمة تكمل
        raise HTTPException(422, "bad photo")


@app.get("/health")
def health():
    return {"ok": True, "model": VERSION}


@app.post("/v1/look")
def look(photos: list[UploadFile] = File(...), title: str = Form(""), description: str = Form("")):
    # description في العقد، وما يستخدمها الموديل
    if len(photos) > 5:
        raise HTTPException(422, "1 to 5 photos")
    if sum(p.size for p in photos) > MAX_TOTAL:
        raise HTTPException(413, "photos too large")
    images = [read_photo(p) for p in photos]
    with lock:
        x = M["eye"].look(images)
        bad = M["checker"].look(images)

    model, table, limits = M["model"], M["table"], M["limits"]
    kind, keys = read_title(title[:200], table)
    contains, maybe, seen = [], [], []
    for score, row, nsfw in zip(food_score(x, model), probabilities(x, model), bad):
        food = verdict(score, limits["food_low"], limits["food_high"])
        order = np.argsort(-row)[:3] if food != "no" else []
        top = [
            {"key": (key := str(model["classes"][i])), "name": table[key]["name"], "group": table[key]["group"], "p": round(float(row[i]), 3)}
            for i in order
        ]
        sure = bool(top) and bool(row[order[0]] >= model["threshold"])
        if top:
            c, m = warnings_for([t["key"] for n, t in enumerate(top) if n == 0 or t["p"] >= 0.1], table)
            contains += c if sure else []
            maybe += m if sure else c + m  # لو مو واثق، «فيه» تصير «ممكن فيه»
        unsafe = verdict(nsfw, limits["unsafe_review"], limits["unsafe_reject"])
        seen.append({"food": food, "food_score": round(float(score), 3), "unsafe": unsafe, "sure": sure, "top": top})
    for key in keys:
        contains += table[key]["contains"]
        maybe += table[key]["may_contain"]
    return {
        "model": VERSION,
        "photos": seen,
        "text": {"kind": kind, "keys": keys, "groups": [table[k]["group"] for k in keys]},  # العائلة، عشان تقارنها بالصورة
        "allergens": {
            "contains": [a for a in ALLERGENS if a in contains],
            "may_contain": [a for a in ALLERGENS if a in maybe and a not in contains],
        },
    }
