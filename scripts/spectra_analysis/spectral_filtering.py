"""
Quick look at the level 3 asteroid extraction and spectral filtering of a level 2B file.

Uses the pipeline functions directly, in the same order as the pipeline:
    1. run.load_level_2                      (via common.load_2b)
    2. run.prepare_spectra                   -> extract_asteroid(cube, mask_index=0), drops pixels with zeros
    3. spectral_filtering.filter_spectra with apply_filters=True, whose steps are called one by one here
       to keep the intermediate spectra:
        a. connect_segments(segments, correct_offset=True)
        b. remove_outliers(spectrum, wavelengths, z_thresh=z_thresh)[0]   for each spectrum
        c. denoise_spectra(cleaned, wavelengths, z_factor=z_factor)       for each spectrum

Prints the number of extracted spectra and filtering stats, and shows two figures: the extracted pixels
over the mask band, and example spectra at each filtering step. Filtering stats use a random sample of
spectra unless --all is given.

Usage:
    uv run scripts/spectra_analysis/spectral_filtering.py <2B fits> [--all] [--save]
"""
import argparse
from pathlib import Path

import matplotlib

BACKEND = matplotlib.get_backend()

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from aspect_pipeline.levels.level_3.level_3_utilities import denoise_spectra, remove_outliers
from aspect_pipeline.levels.level_3.run import prepare_spectra
from aspect_pipeline.levels.level_3.spectral_filtering import connect_segments
from aspect_pipeline.utils.classes import PreparedSpectra

from common import load_2b, output_dir

# Importing level 3 (modules/control_plots.py) sets the Agg backend and LaTeX text rendering; undo both
matplotlib.rcdefaults()
plt.switch_backend(BACKEND)


def plot_extraction(cube: np.ndarray, prepared: PreparedSpectra, wavelength: float) -> plt.Figure:
    """Show the mask band in grey with the extracted pixels in green and the excluded pixels in red.

    Args:
        cube: Level 2B reflectance cube, shape (n_bands, height, width).
        prepared: Output of prepare_spectra.
        wavelength: Wavelength of band 0 in nm, for the title.

    Returns:
        The figure.
    """
    image = cube[0]
    overlay = np.zeros((*image.shape, 4))
    overlay[prepared.coords[:, 0], prepared.coords[:, 1]] = (0, 1, 0, 0.35)
    if len(prepared.excluded_coords):
        overlay[prepared.excluded_coords[:, 0], prepared.excluded_coords[:, 1]] = (1, 0, 0, 0.8)

    fig, ax = plt.subplots(figsize=(9, 7), layout='constrained')
    ax.imshow(image, cmap='gray', vmin=np.percentile(image, 1), vmax=np.percentile(image, 99.5))
    ax.imshow(overlay)
    ax.set_title(f'Band 0 ({wavelength:g} nm): {len(prepared.coords)} extracted (green), '
                 f'{len(prepared.excluded_coords)} excluded for zeros (red)')
    ax.axis('off')
    return fig


def filter_steps(prepared: PreparedSpectra, idx: np.ndarray, z_thresh: float, z_factor: float) -> dict:
    """Run the filter_spectra steps on the selected spectra, keeping each intermediate result.

    Args:
        prepared: Output of prepare_spectra.
        idx: Indices of the spectra to filter.
        z_thresh: Outlier threshold (cfg.analysis.z_thresh).
        z_factor: Denoising factor (cfg.analysis.z_factor).

    Returns:
        Dict with the joined wavelengths in nm ('wl'), the reflectance spectra of shape (n, n_bands)
        after each step: 'uncorrected' (overlap dropped only), 'connected', 'cleaned' and 'smoothed',
        and the bands of the last channel (the one shifted by connect_segments) as 'last_channel'.
    """
    segments = [(prepared.wavelengths[b], prepared.spectra[idx][:, b]) for b in prepared.channel_bands.values()]
    wl, connected, kept = connect_segments(segments, correct_offset=True)
    _, uncorrected, _ = connect_segments(segments, correct_offset=False)

    cleaned = np.empty_like(connected)
    smoothed = np.empty_like(connected)
    for i, spectrum in enumerate(tqdm(connected, desc='Filtering spectra', unit='spec')):
        cleaned[i] = remove_outliers(spectrum, wl, z_thresh=z_thresh)[0]
        smoothed[i] = denoise_spectra(cleaned[i], wl, z_factor=z_factor).flatten()
    last = slice(len(wl) - np.count_nonzero(kept[-1]), len(wl))  # Kept bands of the last channel
    return {'wl': wl, 'uncorrected': uncorrected, 'connected': connected, 'cleaned': cleaned, 'smoothed': smoothed,
            'last_channel': last}


def print_stats(steps: dict, nir2: slice) -> np.ndarray:
    """Print what each filtering step changed.

    Args:
        steps: Output of filter_steps.
        nir2: Bands of the last channel in the joined spectra (the one shifted by connect_segments).

    Returns:
        Number of outliers replaced in each spectrum.
    """
    wl, unc, con, cln, smo = (steps[k] for k in ['wl', 'uncorrected', 'connected', 'cleaned', 'smoothed'])
    offset = np.median(con[:, nir2] - unc[:, nir2], axis=1) / np.mean(unc[:, nir2], axis=1) * 100
    clipped = np.count_nonzero((con == 0) & (unc != 0), axis=1)
    replaced = cln != con
    n_out = np.count_nonzero(replaced, axis=1)
    rms = np.sqrt(np.mean((smo - cln) ** 2, axis=1)) / np.mean(cln, axis=1) * 100

    print(f'\nFiltering stats ({len(con)} spectra, {len(wl)} bands after connecting)')
    print(f'  a. NIR2 offset: median {np.median(offset):+.2f} %, p5 {np.percentile(offset, 5):+.2f} %, '
          f'p95 {np.percentile(offset, 95):+.2f} % of the NIR2 level')
    print(f'     spectra with bands clipped to zero: {np.count_nonzero(clipped)} ({np.sum(clipped)} bands)')
    print(f'  b. outliers replaced per spectrum: median {np.median(n_out):.0f}, mean {np.mean(n_out):.1f}, '
          f'p95 {np.percentile(n_out, 95):.0f}, max {np.max(n_out)}')
    print(f'     spectra with more than half of the bands replaced: {np.count_nonzero(n_out > len(wl) / 2)}')
    top = np.argsort(replaced.mean(axis=0))[::-1][:5]
    print('     most replaced bands: ' + ', '.join(f'{wl[b]:g} nm ({replaced[:, b].mean():.0%})' for b in top))
    print(f'  c. smoothing change (RMS of smoothed - cleaned): median {np.median(rms):.2f} %, p95 {np.percentile(rms, 95):.2f} %')
    print(f'     spectra with zeros after filtering: {np.count_nonzero(np.any(smo <= 0, axis=1))}')
    return n_out


def plot_examples(prepared: PreparedSpectra, idx: np.ndarray, steps: dict, n_out: np.ndarray, nir2: slice) -> plt.Figure:
    """Plot example spectra at each filtering step: raw black, connected red, outliers removed blue, smoothed green.

    Args:
        prepared: Output of prepare_spectra.
        idx: Indices of the filtered spectra in prepared.
        steps: Output of filter_steps.
        n_out: Number of outliers replaced in each filtered spectrum.
        nir2: Bands of the last channel in the joined spectra.

    Returns:
        The figure.
    """
    wl, unc, con, cln, smo = (steps[k] for k in ['wl', 'uncorrected', 'connected', 'cleaned', 'smoothed'])
    brightness = unc.mean(axis=1)
    offset = np.abs(np.median(con[:, nir2] - unc[:, nir2], axis=1) / np.mean(unc[:, nir2], axis=1))
    order = np.argsort(brightness)
    examples = {
        'Brightest': order[-1],
        'Median brightness': order[len(order) // 2],
        'Darkest': order[0],
        'Most outliers': int(np.argmax(n_out)),
        'Largest NIR2 offset': int(np.argmax(offset)),
        'Random': int(np.random.default_rng(1).integers(len(order))),
    }

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), layout='constrained')
    for ax, (name, i) in zip(axes.flat, examples.items()):
        raw = prepared.spectra[idx[i]]
        for b in prepared.channel_bands.values():  # Channels drawn separately, so the overlap band shows
            ax.plot(prepared.wavelengths[b], raw[b], 'k.-', lw=0.8, ms=4)
        ax.plot(wl, con[i], 'r.-', lw=0.8, ms=4)
        ax.plot(wl, cln[i], 'b-', lw=0.8)
        out = cln[i] != con[i]
        ax.plot(wl[out], cln[i][out], 'bo', mfc='none', ms=6)
        ax.plot(wl, smo[i], 'g-', lw=2)
        y, x = prepared.coords[idx[i]]
        ax.set_title(f'{name}: pixel (y={y}, x={x}), {n_out[i]} outliers', fontsize=10)
        ax.set(xlabel='Wavelength [nm]', ylabel='Reflectance')

    handles = [plt.Line2D([], [], color='k', marker='.', label='Before filtering'),
               plt.Line2D([], [], color='r', marker='.', label='a. Segments connected'),
               plt.Line2D([], [], color='b', marker='o', mfc='none', label='b. Outliers removed (circles: replaced)'),
               plt.Line2D([], [], color='g', lw=2, label='c. Smoothed')]
    fig.legend(handles=handles, loc='outside lower center', ncol=4)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('fits', type=Path, help='Level 2B FITS file')
    parser.add_argument('--z-thresh', type=float, default=1.0, help='Outlier threshold (cfg.analysis.z_thresh)')
    parser.add_argument('--z-factor', type=float, default=1.0, help='Denoising factor (cfg.analysis.z_factor)')
    parser.add_argument('--sample', type=int, default=20000, help='Number of random spectra to filter')
    parser.add_argument('--all', action='store_true', help='Filter every spectrum (about 3 min per image)')
    parser.add_argument('--save', action='store_true', help='Save the figures to output/<2B file stem>/ instead of showing them')
    args = parser.parse_args()

    data = load_2b(args.fits)
    prepared = prepare_spectra(data)
    n = len(prepared.spectra)
    print(f'\nExtraction: {n} spectra extracted, {len(prepared.excluded_coords)} excluded for zeros, '
          f'image {prepared.image_shape[1]}x{prepared.image_shape[0]}, {len(prepared.wavelengths)} bands '
          f'({", ".join(f"{ch} {b.stop - b.start}" for ch, b in prepared.channel_bands.items())})')

    if args.all or args.sample >= n:
        idx = np.arange(n)
    else:
        idx = np.sort(np.random.default_rng(0).choice(n, args.sample, replace=False))
    steps = filter_steps(prepared, idx, args.z_thresh, args.z_factor)
    nir2 = steps['last_channel']
    n_out = print_stats(steps, nir2)

    figs = {
        'extraction': plot_extraction(data.cube, prepared, prepared.wavelengths[0]),
        'filtering_examples': plot_examples(prepared, idx, steps, n_out, nir2),
    }
    if args.save:
        out = output_dir(args.fits)
        for name, fig in figs.items():
            fig.savefig(out / f'{name}.png', dpi=130)
        print(f'\nFigures saved to {out}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
