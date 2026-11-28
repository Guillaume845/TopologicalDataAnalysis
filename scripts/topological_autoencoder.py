"""Train two small autoencoders on nested spheres, with and without the topological loss.

The data follows the "spheres" example of Moor et al. (2020), scaled down so
that it trains on a CPU in about a minute: five small spheres in R^21, all
inside one large sphere. A good 2D picture should keep the five small spheres
apart and leave the points of the large sphere around them.

Usage:  python scripts/topological_autoencoder.py
"""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persistence.topological_loss import topological_loss  # noqa: E402


def nested_spheres(n_small=5, points_small=120, points_large=600, dim=21, seed=0):
    rng = np.random.default_rng(seed)

    def sphere(n, radius, center):
        v = rng.normal(size=(n, dim))
        return center + radius * v / np.linalg.norm(v, axis=1, keepdims=True)

    # centers at distance about 2 from the origin: the small spheres (radius 1) lie well inside the large one (radius 5)
    centers = rng.normal(scale=2 / np.sqrt(dim), size=(n_small, dim))
    parts = [sphere(points_small, 1.0, c) for c in centers] + [sphere(points_large, 5.0, np.zeros(dim))]
    labels = np.repeat(np.arange(n_small + 1), [points_small] * n_small + [points_large])
    x = np.vstack(parts)
    return ((x - x.mean(0)) / x.std(0)).astype(np.float32), labels


class AutoEncoder(nn.Module):
    def __init__(self, dim, latent=2, hidden=64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                     nn.Linear(hidden, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                     nn.Linear(hidden, dim))

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


def train(x, weight, epochs=60, batch_size=64, seed=0):
    torch.manual_seed(seed)
    model = AutoEncoder(x.shape[1])
    latent_scale = nn.Parameter(torch.ones(()))  # learned, so that only the shape has to match
    optimizer = torch.optim.Adam(list(model.parameters()) + [latent_scale], lr=1e-3)
    data = torch.from_numpy(x)
    for _ in range(epochs):
        for idx in torch.randperm(len(data)).split(batch_size):
            batch = data[idx]
            reconstruction, z = model(batch)
            loss = nn.functional.mse_loss(reconstruction, batch)
            if weight > 0:
                loss = loss + weight * topological_loss(batch, z, latent_scale)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        return model.encoder(data).numpy()


def fraction_inside(z, labels):
    """Share of the small-sphere points that land inside the disc of the large sphere.

    The disc is centred at the mean of the large-sphere points, with their median distance to it as radius.
    """
    big = z[labels == labels.max()]
    center = big.mean(0)
    radius = np.median(np.linalg.norm(big - center, axis=1))
    return np.mean(np.linalg.norm(z[labels < labels.max()] - center, axis=1) < radius)


def main():
    x, labels = nested_spheres()
    start = time.perf_counter()
    embeddings = {
        "PCA": PCA(2).fit_transform(x),
        "autoencoder, MSE only": train(x, weight=0.0),
        "autoencoder, MSE + topological loss": train(x, weight=0.01),
    }
    print(f"trained in {time.perf_counter() - start:.0f} s")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, (name, z) in zip(axes, embeddings.items()):
        t = trustworthiness(x, z, n_neighbors=10)
        inside = fraction_inside(z, labels)
        print(f"{name:<38} trustworthiness@10 = {t:.3f}   small spheres inside the large one: {inside:.0%}")
        big = labels == labels.max()
        ax.scatter(z[big, 0], z[big, 1], s=4, color="0.75", label="large sphere")
        for k in range(labels.max()):
            ax.scatter(z[labels == k, 0], z[labels == k, 1], s=4, color=f"C{k}")
        ax.set_title(f"{name}\ninside: {inside:.0%}, trustworthiness: {t:.2f}", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].legend(loc="upper right", markerscale=3)
    fig.tight_layout()
    out = ROOT / "figures" / "topological_autoencoder_spheres.png"
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
