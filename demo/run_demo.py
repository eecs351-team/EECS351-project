"""Quick demo: our DSP features on 10 sample faces (5 REAL, 5 FAKE).

python demo/run_demo.py
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
sys.path.insert(0, str(ROOT))

from src.data.face_parquet import decode_face
from src.features.band_features import extract_features
from src.features.noise import extract_noise, gaussian_residual, gray_from_rgb
from src.features.spectral import log_power_spectrum, radial_spectrum

COLORS = {"REAL": "#2667a0", "FAKE": "#c45932"}


def load_faces():
    """Same preprocessing as the full experiments."""
    faces = []
    for row in csv.DictReader(open(DEMO / "sample_faces" / "sources.csv")):
        rgb, _ = decode_face((DEMO / "sample_faces" / row["file"]).read_bytes(), color=True)
        faces.append({"file": row["file"], "label": row["label"],
                      "rgb": rgb, "gray": gray_from_rgb(rgb)})
    return faces


def add_features(face):
    gray = face["gray"]
    face["band"] = extract_features(gray)                 # 11 band ratios (Task 1/2)
    face["radial"] = radial_spectrum(gray, window=True)   # 127-ring spectrum (Task 2)
    face["noise"] = extract_noise(face["rgb"])            # 53 noise features (Task 4)


def print_table(faces):
    print(f"\n{'file':<12}{'label':<7}{'FFT high':>10}{'DWT L1':>10}"
          f"{'noise sigma':>13}{'ACF(0,1)':>10}")
    for face in faces:
        sigma = 10 ** face["noise"]["noise_level"][0] * 255   # wavelet MAD, 8-bit units
        print(f"{face['file']:<12}{face['label']:<7}"
              f"{face['band']['fft_high_energy_ratio']:>10.5f}"
              f"{face['band']['dwt_level1_energy_ratio']:>10.4f}"
              f"{sigma:>13.3f}{face['noise']['noise_acf'][0]:>10.3f}")
    print("(10 images is far too few to classify; see the full results below.)")


def plot(faces, path):
    real = next(f for f in faces if f["label"] == "REAL")
    fake = next(f for f in faces if f["label"] == "FAKE")
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for row, face in enumerate((real, fake)):
        ax = axes[row]
        ax[0].imshow(face["rgb"])
        ax[0].set_title(f"{face['label']}: {face['file']}")
        ax[1].imshow(log_power_spectrum(face["gray"], window=True), cmap="magma")
        ax[1].set_title("log FFT power (Hann window)")
        residual = gaussian_residual(face["gray"])[96:160, 96:160]   # center 64x64
        limit = 3 * residual.std()
        ax[2].imshow(residual, cmap="gray", vmin=-limit, vmax=limit)
        ax[2].set_title("Noise residual I - blur(I), center crop")
        for a in ax[:3]:
            a.axis("off")

    # Radial spectrum of every image
    ax = axes[0, 3]
    rings = np.arange(1, 128) / 256
    for face in faces:
        ax.plot(rings, face["radial"], color=COLORS[face["label"]], alpha=0.6, linewidth=1)
    for label, color in COLORS.items():
        ax.plot([], [], color=color, label=label)
    ax.set(title="Radial spectrum, all 10 images", xlabel="cycles/pixel",
           ylabel="log10 mean power")
    ax.legend()

    # Noise level of every image
    ax = axes[1, 3]
    for x, label in enumerate(COLORS):
        sigma = [10 ** f["noise"]["noise_level"][0] * 255 for f in faces if f["label"] == label]
        ax.scatter(np.full(len(sigma), x), sigma, color=COLORS[label], s=40)
    ax.set(title="Wavelet noise estimate per image", xticks=[0, 1], xticklabels=list(COLORS),
           xlim=(-0.6, 1.6), ylabel="sigma (8-bit units)")
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def print_published():
    """Test accuracy from the full runs (2,000 test images), read from docs/results."""
    def row(name, **match):
        rows = csv.DictReader(open(ROOT / "docs" / "results" / f"{name}.csv"))
        hit = next(r for r in rows if all(r[k] == v for k, v in match.items()))
        return float(hit["test_accuracy"])

    results = [
        ("Task 2  11 band ratios, LR", row("faces_metrics", key="band")),
        ("Task 2  combined spectral (1194), LR", row("faces_metrics", key="combined")),
        ("Task 3  combined spectral, RBF SVM", row("task3_metrics", set_key="combined", clf_key="svm_rbf")),
        ("Task 4  noise features only (53), RBF SVM", row("noise_metrics", set_key="noise_all", clf_key="svm_rbf")),
        ("Task 4  spectral + noise, RBF SVM", row("noise_metrics", set_key="spectral_noise", clf_key="svm_rbf")),
        ("Final   OOF stack, disjoint holdout", row("fusion_improvement_metrics", model="oof_stack", split="holdout")),
    ]
    print("\nFull-run test accuracy (chance = 50%):")
    for name, accuracy in results:
        print(f"  {name:<44}{accuracy:7.1%}")


def main():
    faces = load_faces()
    for face in faces:
        add_features(face)
    print_table(faces)
    path = DEMO / "output" / "demo_output.png"
    plot(faces, path)
    print(f"\nSaved figure: {path.relative_to(ROOT)}")
    print_published()


if __name__ == "__main__":
    main()
