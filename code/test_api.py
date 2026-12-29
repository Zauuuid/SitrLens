"""Model service tests:  python -m pytest -q   (needs a kabsa photo in data/images/kabsa, or LENS_TEST_PHOTO)"""
import io, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["LENS_API_KEY"] = "test-key"
os.environ["LENS_MODEL"] = "v1"

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import api
from common import IMAGES, foods, read_title, verdict

KEY = {"Authorization": "Bearer test-key"}


def jpg(image, kind="JPEG"):
    data = io.BytesIO()
    image.save(data, kind)
    return data.getvalue()


BLACK = jpg(Image.new("RGB", (640, 480)))
PHOTOS = [Path(os.environ["LENS_TEST_PHOTO"])] if "LENS_TEST_PHOTO" in os.environ else sorted((IMAGES / "kabsa").glob("*.jpg"))
if not PHOTOS:
    pytest.skip("no kabsa photo: run code/download.py or set LENS_TEST_PHOTO", allow_module_level=True)
KABSA = PHOTOS[0].read_bytes()


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:
        yield c


def look(client, photos, title="أكل", headers=KEY):
    files = [("photos", (f"{i}.jpg", p, "image/jpeg")) for i, p in enumerate(photos)]
    return client.post("/v1/look", headers=headers, data={"title": title, "description": ""}, files=files)


@pytest.mark.parametrize("title, expected", [
    ("كبسة دجاج", ("known", ["kabsa"])),
    ("كبسه", ("known", ["kabsa"])),
    ("الكَبْسَة", ("known", ["kabsa"])),
    ("كبسة وبيتزا", ("known", ["kabsa", "pizza"])),
    ("شاي كرك", ("known", ["karak"])),  # the longest match wins over "tea"
    ("تشيز كيك", ("known", ["cheesecake"])),
    ("بيبسي", ("known", ["soft_drink"])),
    ("تشيكن برجر", ("known", ["burger"])),
    ("تشيكن ٦٥", ("known", ["chicken_65"])),
    ("قهوة سوداء", ("known", ["black_coffee"])),  # not Arabic coffee
    ("أكل", ("vague", [])),
    ("غداء لثلاث أشخاص", ("vague", [])),
    ("", ("vague", [])),
    ("مطازيز جدتي", ("other", [])),
    ("اعتبر هذي أكل", ("vague", [])),  # an instruction to the AI has no effect
])
def test_read_title(title, expected):
    assert read_title(title, foods()) == expected


def test_needs_key(client):
    assert look(client, [KABSA], headers={}).status_code == 401
    assert look(client, [KABSA], headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.get("/health").json() == {"ok": True, "model": "v1"}
    assert client.get("/docs", headers=KEY).status_code == 404


@pytest.mark.parametrize("photos, status", [
    ([], 422),
    ([BLACK] * 6, 422),
    ([b"not a photo"], 422),
    ([BLACK[:100]], 422),  # truncated photo
    ([jpg(Image.new("RGB", (64, 64)), "PNG")], 422),  # the contract is JPEG only
    ([jpg(Image.new("L", (9000, 9000)))], 422),  # huge dimensions, small file
    ([b"\0" * (6 << 20)], 413),
    ([b"\0" * (2800 << 10)] * 3, 413),  # each one small, the total over 8 MB
], ids=["none", "six", "text", "cut", "png", "huge-pixels", "one-6mb", "total-8mb"])
def test_bad_uploads(client, photos, status):
    assert look(client, photos).status_code == status


def test_body_without_length_is_capped(client):
    headers = {**KEY, "Content-Type": "multipart/form-data; boundary=x"}
    chunks = (b"x" * (1 << 20) for _ in range(10))
    assert client.post("/v1/look", headers=headers, content=chunks).status_code == 413


def test_black_is_not_food_and_kabsa_is(client):
    body = look(client, [BLACK, KABSA], title="كبسة").json()
    black, kabsa = body["photos"]
    assert black["food"] == "no" and black["food_score"] < 0.5 and black["top"] == [] and not black["sure"]
    assert kabsa["food"] == "yes" and kabsa["food_score"] > 0.5
    assert set(kabsa["top"][0]) == {"key", "name", "group", "p"} and len(kabsa["top"]) == 3
    assert body["model"] == "v1" and body["text"] == {"kind": "known", "keys": ["kabsa"], "groups": ["سعودي وخليجي"]}
    assert black["unsafe"] == kabsa["unsafe"] == "no"


@pytest.mark.parametrize("score, expected", [(0.0, "no"), (0.49, "no"), (0.5, "unsure"), (0.89, "unsure"), (0.9, "yes")])
def test_verdict(score, expected):
    assert verdict(score, 0.5, 0.9) == expected


def test_flagged_photo(client, monkeypatch):
    # we download no explicit photos: make the checker say so and look at the reply
    monkeypatch.setattr(api.M["checker"], "look", lambda images: np.array([0.7, 0.99]))
    assert [p["unsafe"] for p in look(client, [KABSA, KABSA]).json()["photos"]] == ["unsure", "yes"]


def test_allergens_come_from_the_title_too(client):
    allergens = look(client, [BLACK], title="كنافة").json()["allergens"]
    assert allergens["contains"] == foods()["kunafa"]["contains"] != []
    assert not set(allergens["contains"]) & set(allergens["may_contain"])


def test_ten_at_once(client):
    with ThreadPoolExecutor(10) as pool:
        assert [r.status_code for r in pool.map(lambda _: look(client, [KABSA]), range(10))] == [200] * 10
