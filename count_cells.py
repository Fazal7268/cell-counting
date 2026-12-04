"""Count cells in synthetic fluorescence-like images and measure counting error."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import feature, filters, measure, morphology, segmentation


def make_image(n_cells, noise, rng, size=256):
    """Draw n_cells soft discs, blur them, and add Gaussian noise."""
    yy, xx = np.mgrid[:size, :size]
    img = np.zeros((size, size))

    for _ in range(n_cells):
        y, x = rng.uniform(15, size - 15, 2)
        radius = rng.uniform(7, 11)
        disc = (yy - y) ** 2 + (xx - x) ** 2 <= radius ** 2
        img[disc] = np.maximum(img[disc], rng.uniform(0.6, 1.0))

    img = filters.gaussian(img, 1.5)
    return np.clip(img + rng.normal(0, noise, img.shape), 0, 1)


def segment(img):
    """Smooth the image, apply Otsu thresholding, and clean up small specks."""
    smooth = filters.gaussian(img, 1.5)
    mask = smooth > filters.threshold_otsu(smooth)
    mask = morphology.opening(mask, morphology.disk(2))
    return ndi.binary_fill_holes(mask)


def count_simple(mask):
    """Count connected components in a binary mask."""
    return int(measure.label(mask).max())


def count_watershed(mask, min_distance=6):
    """Split touching cells using peaks of the Euclidean distance transform."""
    dist = ndi.distance_transform_edt(mask)
    peaks = feature.peak_local_max(
        dist,
        min_distance=min_distance,
        labels=measure.label(mask),
        exclude_border=False,
    )
    markers = np.zeros(mask.shape, dtype=int)
    if len(peaks) > 0:
        markers[peaks[:, 0], peaks[:, 1]] = np.arange(1, len(peaks) + 1)

    labels = segmentation.watershed(-dist, markers, mask=mask)
    return len(np.unique(labels)) - 1, labels


def _evaluate_grid(min_distances=(3, 6, 9, 12), seed=42):
    """Run baseline and min_distance comparisons over one shared synthetic dataset."""
    rng = np.random.default_rng(seed)
    baseline_rows = []
    experiment_rows = []

    for n in (10, 25, 50, 80):
        for noise in (0.05, 0.15, 0.30):
            for trial in range(20):
                mask = segment(make_image(n, noise, rng))
                simple_count = count_simple(mask)
                ws_default = None

                for min_dist in min_distances:
                    ws_count, _ = count_watershed(mask, min_distance=min_dist)
                    if min_dist == 6:
                        ws_default = ws_count
                    err = abs(ws_count - n) / n * 100
                    experiment_rows.append((n, noise, trial, min_dist, ws_count, err))

                if ws_default is None:
                    ws_default, _ = count_watershed(mask, min_distance=6)
                baseline_rows.append((n, noise, trial, simple_count, ws_default))

    return (
        pd.DataFrame(baseline_rows, columns=["true", "noise", "trial", "simple", "watershed"]),
        pd.DataFrame(
            experiment_rows,
            columns=["true", "noise", "trial", "min_distance", "watershed", "error_%"],
        ),
    )


def main():
    df, exp_df = _evaluate_grid()
    for method in ("simple", "watershed"):
        df[f"{method}_error_%"] = (df[method] - df["true"]).abs() / df["true"] * 100

    df.to_csv("results.csv", index=False)
    summary = df.groupby(["true", "noise"])[["simple_error_%", "watershed_error_%"]].mean().round(1)
    print(summary.to_string())

    exp_df.to_csv("min_distance_results.csv", index=False)
    pivot = (
        exp_df.groupby(["true", "min_distance"])["error_%"]
        .mean()
        .unstack("min_distance")
        .round(1)
    )
    print("\nWatershed mean absolute error (%) by min_distance:")
    print(pivot.to_string())

    sample_img = make_image(50, 0.15, np.random.default_rng(1))
    sample_mask = segment(sample_img)
    watershed_count, labels = count_watershed(sample_mask)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    panels = [
        (sample_img, "Input (50 cells drawn)", "gray"),
        (sample_mask, f"Threshold: {count_simple(sample_mask)} found", "gray"),
        (labels, f"Watershed: {watershed_count} found", "nipy_spectral"),
    ]
    for ax, (data, title, cmap) in zip(axes, panels):
        ax.imshow(data, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig("example.png", dpi=150)


if __name__ == "__main__":
    main()
