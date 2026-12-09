import json
import os
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

try:
    import awkward as ak
except ImportError:
    ak = None


def _to_1d_numpy(arr) -> np.ndarray:
    """Safely convert an Awkward Array or NumPy array to a flat 1D NumPy array."""
    if ak is not None and isinstance(arr, ak.Array):
        return ak.to_numpy(ak.ravel(arr))
    return np.ravel(np.asarray(arr))


def open_saved_weights(
    PATH:            str,
    weight_name:     str = "weights",
    json_name:       str = "features",
    clip_percentile: Optional[float] = None,
    weight_idx:      int = -1,
) -> Tuple[np.ndarray, np.ndarray, Optional[List[str]]]:
    """Load OmniFold weights and feature names from PATH.

    Returns final reco weights (step 1), final truth weights (step 2), and feature names.
    If clip_percentile is given, both weight arrays are clipped at that percentile.
    """
    weights = np.load(os.path.join(PATH, weight_name + ".npy"), mmap_mode="r")

    w_reco  = np.array(weights[weight_idx, 0, :], copy=True)
    w_truth = np.array(weights[weight_idx, 1, :], copy=True)

    if clip_percentile is not None:
        final_reco_weights  = np.clip(w_reco,  0, np.percentile(w_reco,  clip_percentile))
        final_truth_weights = np.clip(w_truth, 0, np.percentile(w_truth, clip_percentile))
    else:
        final_reco_weights  = w_reco
        final_truth_weights = w_truth

    json_path = os.path.join(PATH, json_name + ".json")
    if os.path.exists(json_path):
        with open(json_path) as f:
            feature_names = json.load(f)
    else:
        feature_names = None
        print(f"Warning: {json_path} not found, feature names unavailable.")

    return final_reco_weights, final_truth_weights, feature_names


def plot_weight_distributions(
    final_reco_weights:  np.ndarray,
    final_truth_weights: np.ndarray,
    outdir:              str,
    filename:            str = "omnifold_weights",
    title:               str = "OmniFold weight distributions",
    bins:                int = 150,
) -> None:
    """Plot reco (step 1) and truth (step 2) weight distributions side by side."""
    w_reco  = _to_1d_numpy(final_reco_weights)
    w_truth = _to_1d_numpy(final_truth_weights)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, w, label in zip(
        axes,
        [w_reco, w_truth],
        ["Reco weights (Step 1)", "Truth weights (Step 2)"],
    ):
        ax.hist(w, bins=bins, histtype="stepfilled", alpha=0.7)
        ax.axvline(1.0, color="black", linestyle="--", label="Weight = 1")
        ax.set_title(label)
        ax.set_xlabel("OmniFold weight")
        ax.set_ylabel("Events")
        ax.legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{filename}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(outdir, f"{filename}.png"), bbox_inches="tight")
    plt.close(fig)


def plot_feature_row(
    axes:                np.ndarray,
    reco_prior:          np.ndarray,
    truth_prior:         np.ndarray,
    data_reco:           np.ndarray,
    data_truth:          np.ndarray,
    final_reco_weights:  np.ndarray,
    final_truth_weights: np.ndarray,
    bins:                np.ndarray,
    label:               str,
    prior_data_name:     Optional[Sequence[str]] = None,
    **kwargs,
) -> None:
    """Draw one row: detector-level | particle-level."""
    reco_prior          = _to_1d_numpy(reco_prior)
    truth_prior         = _to_1d_numpy(truth_prior)
    data_reco           = _to_1d_numpy(data_reco)
    data_truth          = _to_1d_numpy(data_truth)
    final_reco_weights  = _to_1d_numpy(final_reco_weights)
    final_truth_weights = _to_1d_numpy(final_truth_weights)

    if prior_data_name and len(prior_data_name) == 2:
        prior_name = f" ({prior_data_name[0]})"
        data_name  = f" ({prior_data_name[1]})"
    else:
        if prior_data_name and len(prior_data_name) > 0:
            print("Wrong input for names: `prior_data_name` requires two string inputs: [prior, data].")
            print("Using default: no names")
        prior_name = ""
        data_name  = ""

    # Detector-level
    axes[0].hist(reco_prior, bins=bins, density=True, histtype="step", linewidth=2, label=f"Reco sim{prior_name}, unweighted")
    axes[0].hist(data_reco,  bins=bins, density=True, histtype="step", linewidth=2, label=f"Reco data{data_name}")
    axes[0].hist(reco_prior, bins=bins, density=True, histtype="step", linewidth=2, label=f"Reco sim{prior_name}, Step 1", weights=final_reco_weights)
    axes[0].set_xlabel(label)
    axes[0].set_ylabel("Normalised events")
    axes[0].set_title(f"Detector-level — {label}")
    axes[0].set_xlim(bins[0], bins[-1])
    axes[0].legend(fontsize=9)

    # Particle-level
    axes[1].hist(truth_prior, bins=bins, density=True, histtype="step", linewidth=2, label=f"Truth prior{prior_name}, unweighted")
    axes[1].hist(data_truth,  bins=bins, density=True, histtype="step", linewidth=2, label=f"Truth data{data_name}")
    axes[1].hist(truth_prior, bins=bins, density=True, histtype="step", linewidth=2, label="Unfolded truth, Step 2", weights=final_truth_weights)
    axes[1].set_xlabel(label)
    axes[1].set_ylabel("Normalised events")
    axes[1].set_title(f"Particle-level — {label}")
    axes[1].set_xlim(bins[0], bins[-1])
    axes[1].legend(fontsize=9)


def plot_omnifold_overview(
    feature_rows:    list,
    outdir:          str,
    filename:        str = "omnifold_overview",
    title:           str = "OmniFold stress test",
    prior_data_name: Optional[Sequence[str]] = None,
) -> None:
    """Create a figure with one row per feature and save it."""
    n = len(feature_rows)
    fig, axes = plt.subplots(n, 2, figsize=(17, 4.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]  # ensure 2D indexing works for single row

    for row, row_kwargs in enumerate(feature_rows):
        plot_feature_row(axes[row], **row_kwargs, prior_data_name=prior_data_name)

    fig.suptitle(title, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{filename}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(outdir, f"{filename}.png"), bbox_inches="tight")
    plt.close(fig)


def plot_closure_summary_row(
    axes:                np.ndarray,   # array of 2 axes: [main, ratio]
    truth_prior:         np.ndarray,
    data_reco:           np.ndarray,
    data_truth:          np.ndarray,
    final_truth_weights: np.ndarray,
    bins:                np.ndarray,
    label:               str,
    data_name:           str = "",
    **kwargs,
) -> None:
    """Draw one column: main distribution + ratio panel."""
    truth_prior         = _to_1d_numpy(truth_prior)
    data_reco           = _to_1d_numpy(data_reco)
    data_truth          = _to_1d_numpy(data_truth)
    final_truth_weights = _to_1d_numpy(final_truth_weights)

    if data_name != "":
        data_name = f" ({data_name})"

    bin_centers        = 0.5 * (bins[:-1] + bins[1:])
    counts_truth,    _ = np.histogram(data_truth,  bins=bins, density=True)
    counts_unfolded, _ = np.histogram(truth_prior, bins=bins, density=True, weights=final_truth_weights)

    # Main
    axes[0].hist(data_reco,   bins=bins, density=True, histtype="step", linewidth=2, label=f"Reco data{data_name}")
    axes[0].hist(data_truth,  bins=bins, density=True, histtype="step", linewidth=2, label=f"Truth data{data_name}")
    axes[0].hist(truth_prior, bins=bins, density=True, histtype="step", linewidth=2, label="Unfolded (Step 2)", weights=final_truth_weights)
    axes[0].set_ylabel("Normalised events")
    axes[0].set_title(label)
    axes[0].set_xlim(bins[0], bins[-1])
    axes[0].legend(fontsize=9)
    axes[0].set_xticks([])

    # Ratio
    ratio = np.full_like(counts_truth, np.nan)
    nonzero = counts_truth > 0
    ratio[nonzero] = counts_unfolded[nonzero] / counts_truth[nonzero]

    axes[1].plot(bin_centers, ratio, "o", markersize=3)
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1)
    axes[1].set_ylim(0.5, 1.5)
    axes[1].set_xlim(bins[0], bins[-1])
    axes[1].set_xlabel(label)
    axes[1].set_ylabel("Unf. / Truth")


def plot_closure_summary(
    feature_rows: list,
    outdir:       str,
    filename:     str = "omnifold_closure_summary",
    title:        str = "OmniFold closure — summary",
    ncols:        int = 4,
    data_name:    str = "",
) -> None:
    """Plot closure summary with main + ratio panel for each feature."""
    n     = len(feature_rows)
    ncols = min(ncols, n)
    nrows = (n + ncols - 1) // ncols  # ceiling division

    fig = plt.figure(figsize=(4 * ncols, 4 * nrows))

    gap     = 0.06
    top_pad = 0.25 if nrows == 1 else 0.06
    block_h = (1.0 - top_pad - gap * max(nrows - 1, 0)) / nrows

    gs_rows = []
    for r in range(nrows):
        top    = 1.0 - top_pad - r * (block_h + gap)
        bottom = top - block_h
        gs = fig.add_gridspec(
            2, ncols,
            left=0.06, right=0.98,
            top=top,
            bottom=bottom,
            hspace=0.1,
            wspace=0.4,
            height_ratios=[3, 1],
        )
        gs_rows.append(gs)

    for idx, row_kwargs in enumerate(feature_rows):
        r   = idx // ncols
        col = idx % ncols
        gs  = gs_rows[r]
        ax_main  = fig.add_subplot(gs[0, col])
        ax_ratio = fig.add_subplot(gs[1, col])
        plot_closure_summary_row(np.array([ax_main, ax_ratio]), **row_kwargs, data_name=data_name)

    fig.suptitle(title, y=1.0 - top_pad / 2)
    fig.savefig(os.path.join(outdir, f"{filename}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(outdir, f"{filename}.png"), bbox_inches="tight")
    plt.close(fig)


def plot_single_feature_full(
    feature_row:     dict,
    outdir:          str,
    filename:        str,
    title:           str = "",
    prior_data_name: Optional[Sequence[str]] = None,
) -> None:
    """Plot all 6 detector- and particle-level distributions with clean line styling."""
    if prior_data_name and len(prior_data_name) == 2:
        subtitle = f"Prior: {prior_data_name[0]}   |   Data: {prior_data_name[1]}"
    else:
        subtitle = ""

    reco_prior          = _to_1d_numpy(feature_row["reco_prior"])
    truth_prior         = _to_1d_numpy(feature_row["truth_prior"])
    data_reco           = _to_1d_numpy(feature_row["data_reco"])
    data_truth          = _to_1d_numpy(feature_row["data_truth"])
    final_reco_weights  = _to_1d_numpy(feature_row["final_reco_weights"])
    final_truth_weights = _to_1d_numpy(feature_row["final_truth_weights"])
    bins                = feature_row["bins"]
    label               = feature_row["label"]

    bin_centers = 0.5 * (bins[:-1] + bins[1:])

    # Compute all densities once
    dens_reco_prior,  _ = np.histogram(reco_prior,  bins=bins, density=True)
    dens_truth_prior, _ = np.histogram(truth_prior, bins=bins, density=True)
    dens_reco_step1,  _ = np.histogram(reco_prior,  bins=bins, density=True, weights=final_reco_weights)
    dens_data_reco,   _ = np.histogram(data_reco,   bins=bins, density=True)
    dens_data_truth,  _ = np.histogram(data_truth,  bins=bins, density=True)
    dens_unfolded,    _ = np.histogram(truth_prior, bins=bins, density=True, weights=final_truth_weights)

    fig, (ax_main, ax_ratio) = plt.subplots(
        2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08}
    )

    # --- Main Panel (ax.stairs gives clean line handles instead of boxes) ---
    # Starting priors (subtle gray background + crisp gray outlines)
    ax_main.stairs(dens_truth_prior, bins, fill=True, color="lightgray", alpha=0.35)
    ax_main.stairs(dens_truth_prior, bins, color="dimgray", linewidth=1.4, label="Truth prior (unwt.)")
    ax_main.stairs(dens_reco_prior,  bins, color="dimgray", linewidth=1.4, linestyle=":", label="Reco prior (unwt.)")

    # Step 1 reweighted prior
    ax_main.stairs(dens_reco_step1,  bins, color="C0", linewidth=1.6, linestyle="--", label="Reco prior (Step 1)")

    # Core 3 curves — exact match to closure plot (C0, C1, C2)
    ax_main.stairs(dens_data_reco,   bins, color="C0", linewidth=2.0, label="Reco data")
    ax_main.stairs(dens_data_truth,  bins, color="C1", linewidth=2.2, label="Truth data")
    ax_main.stairs(dens_unfolded,    bins, color="C2", linewidth=2.4, label="Unfolded (Step 2)")

    ymax = max(dens_data_truth.max(), dens_unfolded.max())
    ax_main.set_ylim(0, ymax * 1.15)
    ax_main.set_xlim(bins[0], bins[-1])
    ax_main.set_ylabel("Normalised events")

    # Title + clean subtitle instead of cramming sample names into the legend box
    main_title = title or label
    if subtitle:
        ax_main.set_title(f"{main_title}\n{subtitle}", fontsize=11)
    else:
        ax_main.set_title(main_title, fontsize=12)

    # Single-column borderless legend in the empty upper-left region
    ax_main.legend(
        fontsize=8.5,
        loc="upper left",
        frameon=False,
    )

    # --- Ratio Panel (Unfolded / Truth only, matching C2 green) ---
    nonzero = dens_data_truth > 0
    ratio_unf = np.where(nonzero, dens_unfolded / np.where(nonzero, dens_data_truth, 1), np.nan)

    ax_ratio.plot(bin_centers, ratio_unf, "o", color="C2", markersize=3.5, label="Unfolded / Truth")
    ax_ratio.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax_ratio.set_ylim(0.5, 1.5)
    ax_ratio.set_xlim(bins[0], bins[-1])
    ax_ratio.set_xlabel(label)
    ax_ratio.set_ylabel("Unf. / Truth")

    fig.savefig(os.path.join(outdir, f"{filename}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(outdir, f"{filename}.png"), bbox_inches="tight")
    plt.close(fig)