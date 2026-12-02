# Deploy the demo on a free Hugging Face Space

The Space only needs the trained weights. It does not download FruitNet.

1. Create a Space at [huggingface.co/new-space](https://huggingface.co/new-space). Choose the Gradio SDK and the free CPU basic hardware. The Space can be public.
2. Put these paths at the root of the Space:
   - `app.py`
   - `requirements.txt`
   - `fruitcv/` (the package)
   - `models/defect_classifier.joblib`
   - `models/model_card.json`
   - `examples/` (the ten FruitNet preview images and `ATTRIBUTION.md`)
3. Either upload that set, or push this git repository and set the Space SDK to Gradio with `app.py` as the app file. Hardware secrets are not required.
4. If the Space asks for a README header, this block matches the pinned Gradio version:

```yaml
---
title: Fruit grading
emoji: 🍎
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: mit
---
```

5. Open the Space, upload a fruit photograph, and confirm three things: a Good or Defect score, a segmentation mask, and the four db1 sub-band images.
6. The score shown in the app is the held-out FruitNet accuracy stored in `models/model_card.json`. It is not Table 4.17, Table 4.18, or the paper's 95.6%.

The first build installs the packages in `requirements.txt`. CPU basic is enough: one 256×256 image, a short wavelet, and a scikit-learn `predict`.
