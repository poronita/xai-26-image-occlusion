# Occlusion maps for handwritten digits

**Question:** Which pixels does a digit classifier actually lean on?

## Result

![result](figure.png)

| digit | largest_drop | drop_on_blank_pixels |
|---|---|---|
| 0 | 0.3281 | 0.0257 |
| 1 | 0.6197 | 0.0169 |
| 2 | 0.5193 | 0.0027 |
| 3 | 0.2398 | 0.005 |
| 4 | 0.2966 | 0.0136 |
| 5 | 0.5307 | 0.0257 |
| 6 | 0.4531 | 0.0112 |
| 7 | 0.5835 | 0.0227 |
| 8 | 0.6692 | 0.0102 |
| 9 | 0.4654 | 0.0267 |

Blanking inked strokes costs far more probability than blanking background.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

8x8 images are tiny. Blanking a patch also creates images unlike the training ones.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
