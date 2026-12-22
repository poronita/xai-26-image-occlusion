"""Slide a 2x2 blank over each digit and record the probability drop."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

SEED = 97


def occlusion_map(prob, image, label, patch=2):
    base = prob(image.reshape(1, -1))[0, label]
    heat = np.zeros((8, 8))
    count = np.zeros((8, 8))
    for r in range(9 - patch):
        for c in range(9 - patch):
            z = image.reshape(8, 8).copy()
            z[r:r + patch, c:c + patch] = 0
            drop = base - prob(z.reshape(1, -1))[0, label]
            heat[r:r + patch, c:c + patch] += drop
            count[r:r + patch, c:c + patch] += 1
    return heat / count


def run():
    X, y = load_digits(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=SEED, stratify=y)
    model = SVC(gamma=0.001, C=10, probability=True, random_state=SEED).fit(Xtr, ytr)
    rows, fig = [], plt.figure(figsize=(10, 4.5))
    for d in range(10):
        image = Xte[yte == d][0]
        heat = occlusion_map(model.predict_proba, image, d)
        rows.append({"digit": d, "largest_drop": heat.max(),
                     "drop_on_blank_pixels": heat[image.reshape(8, 8) == 0].mean()})
        ax = fig.add_subplot(2, 5, d + 1)
        ax.imshow(image.reshape(8, 8), cmap="gray_r")
        ax.imshow(np.clip(heat, 0, None), cmap="Reds", alpha=0.6)
        ax.axis("off")
    return pd.DataFrame(rows), fig


if __name__ == "__main__":
    from report import save

    save(*run())
