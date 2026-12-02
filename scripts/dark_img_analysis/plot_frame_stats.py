"""
Plot per-frame mean ± SD of a Level 1A dark FITS file, raw and as residuals from the
per-exposure group average.

Usage:
    uv run scripts/dark_img_analysis/plot_frame_stats.py outputs/darks/darks_2026/111/asp_1A_sc_vis_111__1_1.fits
    uv run scripts/dark_img_analysis/plot_frame_stats.py <fits> --save vis_111_frame_stats.png
"""
import argparse
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from aspect_pipeline.utils.loggin_config import setup_logging
from analyse_darks import DarkCube, load_dark_fits

logger = logging.getLogger(__name__)


def group_by_exposure(exposures: np.ndarray) -> list[np.ndarray]:
    """
    Group frame indices by exactly equal exposure time, in order of first appearance.

    Args:
        exposures: Exposure time of each frame [s], shape (frames,).

    Returns:
        List of index arrays, one per distinct exposure time.
    """
    groups: dict[float, list[int]] = {}
    for i, exp in enumerate(exposures):
        groups.setdefault(float(exp), []).append(i)
    return [np.array(idx) for idx in groups.values()]


def frame_stats(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the mean and standard deviation over all pixels of each frame.

    Args:
        data: Frame data [DN], shape (frames, rows, columns).

    Returns:
        Tuple (mean, sd), each of shape (frames,) [DN].
    """
    return data.mean(axis=(1, 2)), data.std(axis=(1, 2))


def residuals(data: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """
    Subtract the pixel-wise average of each exposure group from the frames in that group.

    Args:
        data: Frame data [DN], shape (frames, rows, columns).
        groups: Frame index arrays, one per exposure group.

    Returns:
        Residual frames [DN], same shape as data.
    """
    res = np.empty_like(data)
    for idx in groups:
        res[idx] = data[idx] - data[idx].mean(axis=0)
    return res


def format_exposure(seconds: float) -> str:
    """
    Format an exposure time in milliseconds.

    Args:
        seconds: Exposure time [s].

    Returns:
        Label in ms with 3 significant digits, such as '0.062 ms', '0.997 ms' or '400 ms'.
    """
    return f"{seconds * 1e3:.3g} ms"


def format_wavelengths(wavelengths: np.ndarray) -> str:
    """
    Format the distinct wavelengths of a file for a title.

    Args:
        wavelengths: Wavelength of each frame [nm].

    Returns:
        Label such as '750 nm' or '750, 800 nm'.
    """
    unique = list(dict.fromkeys(float(w) for w in wavelengths))
    return ", ".join(f"{w:g}" for w in unique) + " nm"


def _draw_panel(ax: plt.Axes, mean: np.ndarray, sd: np.ndarray, groups: list[np.ndarray],
                exposures: np.ndarray, title: str) -> None:
    """Draw mean ± SD per frame with dividers and exposure labels between groups."""
    x = np.arange(len(mean))
    ax.errorbar(x, mean, yerr=sd, fmt="o", color="steelblue", ecolor="steelblue", elinewidth=1.2)

    ax.set_title(title)
    ax.set_xlabel("Frame index")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("DN")
    ax.grid(True, linestyle="--", alpha=0.6)

    for idx in groups[1:]:
        ax.axvline(idx[0] - 0.5, color="red", linewidth=2.5)

    y_min = float(np.min(mean - sd))
    for idx in groups:
        ax.text(
            (idx[0] + idx[-1]) / 2, y_min, format_exposure(float(exposures[idx[0]])),
            ha="center", va="bottom", fontsize=14, fontweight="bold",
        )


def print_frame_stats(cube: DarkCube, groups: list[np.ndarray], raw_mean: np.ndarray, raw_sd: np.ndarray,
                      res_mean: np.ndarray, res_sd: np.ndarray) -> None:
    """
    Print raw and residual mean and SD [DN] per frame, and per exposure group the
    average of the frame raw means, raw SDs and residual SDs.

    Args:
        cube: Loaded Level 1A dark data.
        groups: Frame index arrays, one per exposure group.
        raw_mean: Raw mean of each frame [DN].
        raw_sd: Raw SD of each frame [DN].
        res_mean: Residual mean of each frame [DN].
        res_sd: Residual SD of each frame [DN].
    """
    print(f"{cube.channel} ({format_wavelengths(cube.wavelengths)}) — {cube.path.name}")
    header = f"{'Frame':>7}  {'Raw mean':>10}  {'Raw SD':>8}  {'Res mean':>9}  {'Res SD':>8}   [DN]"
    for idx in groups:
        ids = [cube.frame_ids[i] for i in idx]
        print()
        print(f"{format_exposure(float(cube.exposures[idx[0]]))}: frames {ids[0]}–{ids[-1]}")
        print(header)
        for i in idx:
            print(f"{cube.frame_ids[i]:>7}  {raw_mean[i]:>10.2f}  {raw_sd[i]:>8.2f}  {res_mean[i]:>9.3f}  {res_sd[i]:>8.2f}")
        print(f"{'group':>7}  {raw_mean[idx].mean():>10.2f}  {raw_sd[idx].mean():>8.2f}  {'':>9}  {res_sd[idx].mean():>8.2f}")
    print()


def plot_frame_stats(cube: DarkCube, save: Path | None = None, verbose: bool = False) -> None:
    """
    Plot raw and residual per-frame mean ± SD [DN] side by side.

    Args:
        cube: Loaded Level 1A dark data.
        save: If given, write the figure to this path instead of showing it.
        verbose: If True, also print the per-frame and per-group statistics.
    """
    groups = group_by_exposure(cube.exposures)
    raw_mean, raw_sd = frame_stats(cube.data)
    res_mean, res_sd = frame_stats(residuals(cube.data, groups))

    if verbose:
        print_frame_stats(cube, groups, raw_mean, raw_sd, res_mean, res_sd)

    label = f"{cube.channel} ({format_wavelengths(cube.wavelengths)})"
    fig, (ax_raw, ax_res) = plt.subplots(1, 2, figsize=(16, 6))
    _draw_panel(ax_raw, raw_mean, raw_sd, groups, cube.exposures, f"{label} — Raw per-frame mean±SD")
    _draw_panel(ax_res, res_mean, res_sd, groups, cube.exposures, f"{label} — Residual per-frame mean±SD")
    fig.tight_layout()

    if save is not None:
        fig.savefig(save, dpi=150)
        logger.info(f"Saved figure to {save}")
        plt.close(fig)
    else:
        plt.show()


def main() -> None:
    """Command line interface for plotting per-frame dark statistics."""
    parser = argparse.ArgumentParser(prog="plot_frame_stats")
    parser.add_argument("fits_file", help="Path to a Level 1A FITS file (Vis, NIR1 or NIR2)")
    parser.add_argument("--save", default=None, help="Write the figure to this path instead of showing it")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Print raw and residual mean and SD per frame and per exposure group")
    args = parser.parse_args()
    setup_logging("INFO")

    try:
        cube = load_dark_fits(Path(args.fits_file).expanduser())
    except (ValueError, OSError) as e:
        logger.error(str(e))
        sys.exit(1)

    save = Path(args.save).expanduser() if args.save else None
    plot_frame_stats(cube, save=save, verbose=args.verbose)


if __name__ == "__main__":
    main()
