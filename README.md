# SitrLens

**Food recognition for the food people eat in Saudi Arabia.**
Give it a photo: it says food or not, the top 3 dishes, and the usual allergens of that dish.

129 foods (Saudi, Gulf, Yemeni, Levantine, Indian, Asian, sweets, drinks). Google's [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-224) stays frozen, and a small head trained on open data sits on top. It runs on your machine.

[Model on Hugging Face](https://huggingface.co/ZauuuiD/SitrLens)

## Installation

Needs Python 3.11. A GPU helps but is not required.

```bash
git clone https://github.com/Zauuuid/SitrLens.git
cd SitrLens
python -m venv .venv
.venv\Scripts\activate          # macOS and Linux: source .venv/bin/activate
pip install torch torchvision   # for NVIDIA, pick your build at pytorch.org
pip install -r requirements.txt
python code/try.py photo.jpg
```

<details>
<summary>Run it as a local API</summary>

```bash
export LENS_API_KEY=choose-a-key        # PowerShell: $env:LENS_API_KEY="choose-a-key"
python -m uvicorn api:app --app-dir code --host 127.0.0.1 --port 8077
curl -H "Authorization: Bearer choose-a-key" -F "photos=@photo.jpg" http://127.0.0.1:8077/v1/look
```
</details>

## Customization

Press **Use this template** to get your own copy.

1. Add a dish: one line in [`lists/foods.csv`](lists/foods.csv).
2. Put 30 or more photos in `data/images/<key>/`.
3. Train. It writes a new `models/vN` and never overwrites:

```bash
python code/download.py   # public datasets (the two Roboflow sets are a manual download into data/raw)
python code/train.py
python code/limits.py
```

## Accuracy and limits

- Top 1: 78% on similar photos, 75% on a source it never saw.
- 54 of the 129 foods have no training photos yet and are unmeasured.
- **Allergens are a guess from the dish name.** Never use this to decide that food is safe to eat.

## Credits and license

Thanks to [Google](https://huggingface.co/google), [Falconsai](https://huggingface.co/Falconsai), [ssalahmari](https://huggingface.co/ssalahmari), [arar tawil](https://www.kaggle.com/araraltawil), [SohlHealth](https://huggingface.co/SohlHealth), [gfbati](https://huggingface.co/gfbati), [dataset-su5vn](https://universe.roboflow.com/dataset-su5vn), [meto](https://universe.roboflow.com/meto) and [Open Images](https://storage.googleapis.com/openimages/web/index.html). Sources and their licenses: [ATTRIBUTION.md](ATTRIBUTION.md).

Code and model: [Apache-2.0](LICENSE).

<sub>food recognition · Arabic food · Saudi food · Middle Eastern cuisine · kabsa · mandi · shawarma · nutrition · SigLIP2 · تعرف على الأكل من الصورة</sub>
