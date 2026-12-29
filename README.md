<div align="center">

<img src="assets/logo.svg" width="96" alt="SitrLens logo">

# SitrLens

**Show it a plate. It tells you what food it is.**

Food recognition for the food people actually eat in Saudi Arabia:<br>
Saudi, Gulf, Yemeni, Levantine, Jordanian, Indian, Asian, sweets and drinks.

[**Quick start**](#quick-start) · [Make it yours](#make-it-yours) · [Foods](#what-it-knows) · [Accuracy](#accuracy) · [Thanks](#thanks) · [العربية](#العربية)

![Code license](https://img.shields.io/badge/license-Apache--2.0-0f5c46)
![Python](https://img.shields.io/badge/python-3.11-163a30)
![Foods](https://img.shields.io/badge/foods-129-e6b450)

</div>

<br>

<img src="assets/pipeline.svg" width="100%" alt="How SitrLens works">

## What you get

- **Food or not food** for any photo.
- **Dish name**, top 3 with probabilities, and a "not sure" answer when it should not guess.
- **Allergen guess** from the dish name: wheat, milk, egg, nuts, sesame, soy, fish, shellfish.
- **Local API** (FastAPI), runs on your own machine. No tokens, no per-image cost.
- **Train your own version** in one command, and add a dish by adding one line.

Good for nutrition apps, food logging, restaurant menus, food sharing, smart kitchens and research.

## Quick start

Needs Python 3.11. A GPU helps but is not required. The first run downloads the base models from Hugging Face.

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
<summary><b>Run it as a service</b></summary>

Pick a key and set it as `LENS_API_KEY` in your terminal, then start the server:

```bash
export LENS_API_KEY=choose-a-key        # PowerShell: $env:LENS_API_KEY="choose-a-key"
python -m uvicorn api:app --app-dir code --host 127.0.0.1 --port 8077
```

```bash
curl -H "Authorization: Bearer YOUR_KEY" -F "photos=@photo.jpg" -F "title=كبسة" http://127.0.0.1:8077/v1/look
```

`/v1/look` takes 1 to 5 JPEG photos and an optional Arabic title. It returns food or not, the top dishes, an unsafe-image flag and the allergen guess. `/health` returns the running version.
</details>

<details>
<summary><b>Train your own version</b></summary>

The images are **not** in this repository. They belong to their authors, so you download them from the source:

```bash
python code/download.py          # collects the public datasets into data/images/
python code/train.py             # saves a new models/vN, never overwrites
python code/limits.py            # thresholds for the new version
python -m pytest -q code
```

The two Roboflow sets need a free account: download them as **COCO JSON** and put the zip files in `data/raw/`.

**Add a dish:** add one line to `lists/foods.csv`, put 30 or more photos in `data/images/<key>/`, train again.
</details>

## Make it yours

Press **Use this template** at the top of the GitHub page (or download the ZIP). You get a clean copy for your own project, then add your work on top:

| Your files | Where |
|---|---|
| Your food photos | `data/images/<key>/` (ignored by git, so they stay on your machine) |
| Your dishes | one line each in `lists/foods.csv` |
| Your trained model | `python code/train.py` writes `models/v2`, `v1` stays as it is |
| Your app or server | call the local API, or import from `code/` |

Apache-2.0: free to use and change, commercial use included. Keep the license and the credits.

## What it knows

129 foods. 54 of them have **no training photos yet**: they are recognised from their English description only, and their accuracy is not measured.

| Group | المجموعة | Foods |
|---|---|---|
| Saudi & Gulf | سعودي وخليجي | 28 |
| Yemeni | يمني | 6 |
| Levantine, Jordanian & Egyptian | شامي ومصري | 21 |
| Indian & Pakistani | هندي وباكستاني | 14 |
| Chinese & Asian | صيني وآسيوي | 9 |
| Arabic sweets | حلا عربي | 13 |
| Desserts | حلا عام | 8 |
| Everyday meals | وجبات عامة | 16 |
| Drinks | مشروبات | 14 |

<details>
<summary><b>All 129 foods</b></summary>

**Saudi & Gulf**<br>
كبسة (kabsa) · جريش (jareesh) · مندي (mandi) · سليق (saleeg) · حنيذ (haneeth) · مرقوق (margoog) · هريس (harees) · رز حساوي (hasawi rice) · رز مديني (madini rice) · صيادية (sayadieh) · مغش (mughash) · مليحية (maliheyya) · بكيلة (bukayla) · رقش (raqash) · كبيبة حائل (kubaiba hail) · كليجا (kleija) · خبز المقناة (khubz muqnah) · عريكة (areeka) · معصوب (masoub) · عصيدة (aseeda) · ثريد (tharid) · مطبق (mutabbaq) · مقلقل (megalgel) · خبز رقاق (markook) · بلاليط (balaleet) · مضروبة (madrouba) · مموش (mumawwash) · مطبق سمك (mutabbaq samak)

**Yemeni**<br>
فحسة (fahsa) · مرق (marag) · لحوح (lahoh) · ملوج (malooga) · شفوت (shafoot) · سحاوق (zhoug)

**Levantine, Jordanian & Egyptian**<br>
شاورما (shawarma) · فلافل (falafel) · حمص (hummus) · متبل (mutabbal) · فول (ful) · كبة (kibbeh) · تبولة (tabbouleh) · فتوش (fattoush) · مناقيش وفطاير (manakish) · منسف (mansaf) · مقلوبة (maqluba) · مسخن (musakhan) · محاشي وورق عنب (mahashi) · كشري (koshari) · مجدرة (mujaddara) · شيشبرك (shishbarak) · شكشوكة (shakshuka) · ملوخية (mulukhiyah) · مكرونة بالبشاميل (bechamel) · كباب ومشاوي (grill) · سمبوسة (samosa)

**Indian & Pakistani**<br>
برياني (biryani) · إيدام هندي (كاري وقورما وبتر تشكن) (curry) · تشكن 65 (chicken 65) · تندوري وتكا (tandoori) · عدس دال (dal) · بانير (paneer) · حمص هندي (chole) · خبز نان (naan) · شباتي (chapati) · براتا (paratha) · دوسا (dosa) · بكورة (pakora) · جلاب جامون (gulab jamun) · جلابي (jalebi)

**Chinese & Asian**<br>
رز مقلي (صيني وناسي قورينق) (fried rice) · نودلز (noodles) · ساتيه (satay) · رندانق (rendang) · ديم سم ودمبلنق (dumplings) · دجاج صيني بالصوص (chinese chicken) · سبرنق رول (spring rolls) · سوشي (sushi) · رامن (ramen)

**Arabic sweets**<br>
لقيمات (luqaimat) · أم علي (umm ali) · مهلبية (muhalabiya) · عيش السرايا (esh saraya) · قرص عقيلي (gers ogaily) · حلوى عمانية (omani halwa) · كنافة (kunafa) · قطايف (qatayef) · بقلاوة (baklava) · بسبوسة (basbousa) · معمول (maamoul) · رز بحليب (rice pudding) · تمر (dates)

**Desserts**<br>
كيك (cake) · تشيز كيك (cheesecake) · دونات (donuts) · بان كيك ووافل (pancakes) · كوكيز (cookies) · كرواسون (croissant) · آيس كريم (ice cream) · شوكولاتة (chocolate)

**Everyday meals**<br>
برجر (burger) · بيتزا (pizza) · بطاطس مقلي (fries) · دجاج مقلي بروستد (fried chicken) · دجاج مشوي (grilled chicken) · سمك مقلي (fried fish) · ستيك (steak) · مكرونة (pasta) · لازانيا (lasagna) · ساندويتش (sandwich) · سلطة (salad) · شوربة (soup) · رز أبيض (white rice) · بيض وأومليت (omelette) · خبز (bread) · فواكه (fruit)

**Drinks**<br>
قهوة سعودية (arabic coffee) · قهوة سوداء (تركية واسبريسو) (black coffee) · لاتيه وكابتشينو (milk coffee) · قهوة باردة (iced coffee) · شاي (tea) · شاي كرك وحليب (karak) · كركديه (hibiscus) · عصير برتقال (orange juice) · ليمون وموهيتو (lemonade) · عصير كوكتيل وسموذي (smoothie) · ميلك شيك (milkshake) · لبن ولاسي (laban) · مشروب غازي (soft drink) · موية (water)
</details>

## Accuracy

Version 1, measured on the 75 foods that have photos (2,898 test images):

| | Top 1 | Top 3 |
|---|---|---|
| Photos similar to training | 78% | 89% |
| Photos from a source it never saw | 75% | 87% |

- Knows a photo is food: 99.6%. Knows it is not food: 98.0%.
- On unseen sources, when it says it is sure it is right 91% of the time.
- **Weakest:** Madini rice (16%), tandoori and tikka (23%), manakish (26%), paratha (27%). Saudi and Gulf as a group is 63%.

Full numbers are in [`models/v1/report.json`](models/v1/report.json).

## Limits

- **Allergens are a guess from the dish name.** A photo cannot show the cashews inside a sauce. Never tell anyone a food is free of an allergen, and never use this to decide that food is safe to eat.
- No calories or nutrients yet.
- It names one dish per photo. A table with many dishes will confuse it.
- The unsafe-image checker is a separate public model. Its false alarms were measured, its catch rate was not.

## Roadmap

More photos, especially Yemeni and Hadrami dishes, then a fixed real-world exam, a stronger eye, and in the end our own model.

Contributions of **your own** food photos, missing dishes and fixes are welcome: open an issue.

## Thanks

SitrLens exists because these people shared their work. Thank you.

| Who | What we used | License |
|---|---|---|
| [Google](https://huggingface.co/google) | [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-224), the image eye | Apache-2.0 |
| [Falconsai](https://huggingface.co/Falconsai) | [NSFW image detection](https://huggingface.co/Falconsai/nsfw_image_detection) | Apache-2.0 |
| [ssalahmari](https://huggingface.co/ssalahmari) | [Saudi Traditional Food](https://huggingface.co/datasets/ssalahmari/Saudi_Traditional_Food) | MIT |
| [arar tawil](https://www.kaggle.com/araraltawil) | [Arabic Food 101](https://www.kaggle.com/datasets/araraltawil/arabic-food-101) | CC0 |
| [SohlHealth](https://huggingface.co/SohlHealth) | [Enhanced Indian Food](https://huggingface.co/datasets/SohlHealth/enhanced-indian-food-classification) | CC BY 4.0 |
| [gfbati](https://huggingface.co/gfbati) | [Saudi dates (SoDa)](https://huggingface.co/datasets/gfbati/soda) | CC BY 4.0 |
| [dataset-su5vn](https://universe.roboflow.com/dataset-su5vn) | [Saudi_Food](https://universe.roboflow.com/dataset-su5vn/saudi_food) | CC BY 4.0 |
| [meto](https://universe.roboflow.com/meto) | [egypt-food](https://universe.roboflow.com/meto/egypt-food) | CC BY 4.0 |
| [Open Images](https://storage.googleapis.com/openimages/web/index.html) and its photographers | Food and not-food photos, each author in [`lists/openimages_index.csv`](lists/openimages_index.csv) | CC BY 2.0 |
| [Saudi Food and Drug Authority](https://www.sfda.gov.sa) | Allergen book used to check 24 dishes | Reference |

## العربية

<div dir="rtl">

**وريه الصحن، يقول لك وش الأكل.**

SitrLens موديل يتعرف على الأكل من صورته، ومركز على الأكل الموجود في السعودية: سعودي وخليجي، يمني، شامي وأردني ومصري، هندي وباكستاني، صيني وآسيوي، حلا ومشروبات. ينفع لأي مشروع له علاقة بالأكل والشرب والتغذية.

| يعطيك | |
|---|---|
| أكل أو لا | 99.6% على صور الأكل |
| اسم الطبق | 129 صنف، 54 منها بدون صور تدريب وما قسنا دقتها |
| الحساسية | **تخمين من اسم الطبق فقط** |

**تجربه:** ثبّت المكتبات (شوف [Quick start](#quick-start)) ثم `python code/try.py photo.jpg`.

**تنبيه:** ما يحسب السعرات، وما يقدر يقول إن الأكل آمن أو خالي من مسببات الحساسية. الصورة ما تكشف هذا.

**شكراً** لكل من نشر بياناته وموديلاته، وأسماؤهم في [Thanks](#thanks).

</div>

## License

Code and model weights: [Apache-2.0](LICENSE) © 2026 ZauuuiD. The datasets keep their own licenses, listed in [ATTRIBUTION.md](ATTRIBUTION.md). Built by [ZauuuiD](https://github.com/Zauuuid).

---

<sub>food recognition · food image classification · Arabic food · Saudi food · Gulf cuisine · Yemeni food · Levantine · Jordanian · Egyptian · Middle Eastern food AI · kabsa · mandi · haneeth · jareesh · shawarma · kunafa · nutrition app · allergen · SigLIP2 · computer vision · تعرف على الأكل من الصورة · ذكاء اصطناعي للأكل · أكل سعودي · أكلات شعبية · كبسة · مندي · حنيذ · تغذية</sub>
