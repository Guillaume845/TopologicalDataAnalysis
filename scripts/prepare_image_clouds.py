"""Turn the 20 raw image clouds into a small file that the notebook can use.

Each raw file `cloud{i}.txt` holds 72 rows of 16384 numbers: the 128x128 images
of one object photographed every 5 degrees on a turntable (the COIL-20 images).
The raw files take 363 MB, so the repository only keeps what the analysis needs:

- the 72x72 distance matrix of each object, from which the Rips filtrations are built;
- a 3D MDS embedding of the 1440 images together, used for the picture;
- the first image (0 degrees) of each object, as a thumbnail.

Usage:  python scripts/prepare_image_clouds.py path/to/folder/with/clouds
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.manifold import MDS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persistence import distance_matrix  # noqa: E402


def main(folder):
    folder = Path(folder)
    clouds = [np.loadtxt(folder / f"cloud{i}.txt") for i in range(1, 21)]
    distances = np.stack([distance_matrix(c) for c in clouds]).astype(np.float32)
    images = np.vstack(clouds)
    labels = np.repeat(np.arange(1, 21), [len(c) for c in clouds])
    # One MDS on all the images, so that the 20 objects share the same frame and scale.
    # Separate MDS runs would put each object in its own arbitrary frame.
    embedding = MDS(n_components=3, n_init=1, random_state=0, dissimilarity="euclidean").fit_transform(images)
    thumbnails = np.stack([(255 * c[0].reshape(128, 128)).round() for c in clouds]).astype(np.uint8)
    out = ROOT / "data" / "image_clouds.npz"
    np.savez_compressed(out, distances=distances, embedding=embedding.astype(np.float32), labels=labels,
                        thumbnails=thumbnails)
    print(f"{len(clouds)} clouds of shape {clouds[0].shape}; wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
