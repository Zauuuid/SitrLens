---
license: apache-2.0
language: [ar, en]
pipeline_tag: image-classification
base_model: google/siglip2-base-patch16-224
base_model_relation: adapter
tags: [food, food-recognition, food-classification, arabic, saudi-food, middle-eastern-food, yemeni-food, nutrition, siglip2]
---

# SitrLens

Food recognition for food eaten in Saudi Arabia: 129 foods (Saudi, Gulf, Yemeni, Levantine, Jordanian, Egyptian, Indian, Asian, sweets, drinks). A linear head on frozen SigLIP2 image features.

`model.npz` holds the head (NumPy arrays, no pickle). Code, food table and usage: https://github.com/Zauuuid/SitrLens

| | Top 1 | Top 3 |
|---|---|---|
| Similar photos | 78% | 89% |
| Unseen source | 75% | 87% |

Accuracy covers the 75 foods that have training photos. The other 54 are recognised from text descriptions and are unmeasured.

**Not for food safety.** Allergens are a guess from the dish name. A photo cannot show what is inside a dish.

Training data and credits: https://github.com/Zauuuid/SitrLens/blob/main/ATTRIBUTION.md
