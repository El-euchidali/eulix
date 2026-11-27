"""Euler characteristic curve and surface of a synthetic image, saved as a figure.

Run from the repository root:  python examples/quickstart.py
Needs numpy and matplotlib.
"""

import matplotlib.pyplot as plt
import numpy as np

import eulix


def blobs(size, n_blobs, seed):
    """A smooth image with values in [0, 1]: a sum of Gaussian bumps at random places."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    image = np.zeros((size, size))
    for cx, cy, width in zip(rng.random(n_blobs), rng.random(n_blobs), rng.uniform(0.03, 0.08, n_blobs)):
        image += np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * width**2))
    return image / image.max()


image1, image2 = blobs(128, 25, seed=0), blobs(128, 25, seed=1)
thresholds = np.linspace(0, 1, 64)

exact = eulix.euler_curve(image1, thresholds)
soft = eulix.euler_curve(image1, thresholds, temperature=0.03)
surface = eulix.euler_surface(image1, image2, thresholds)

figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
axes[0].imshow(image1, cmap="gray")
axes[0].set_title("image")
axes[0].set_axis_off()
axes[1].step(thresholds, exact, where="post", label="exact")
axes[1].plot(thresholds, soft, label="temperature = 0.03")
axes[1].set_xlabel("threshold")
axes[1].set_title("Euler characteristic curve")
axes[1].legend()
picture = axes[2].imshow(surface.T, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r", aspect="auto")
axes[2].set_xlabel("threshold on image 1")
axes[2].set_ylabel("threshold on image 2")
axes[2].set_title("Euler characteristic surface of two images")
figure.colorbar(picture, ax=axes[2])
figure.savefig("docs/quickstart.png", dpi=130)
print("saved docs/quickstart.png")
