"""
Quick look at the level 3 spectral parameters of a level 2B file.

Uses the pipeline functions directly, in the same order as the pipeline:
    1. run.load_level_2                      (via common.load_2b)
    2. run.prepare_spectra
    3. spectral_filtering.filter_spectra     (apply_filters=True, as with data_filtering True; the Vis/NIR1
                                              gap is measured on the same spectra before filtering)
    4. spectral_parameters.calculate_spectral_parameters, whose steps are called one by one here:
        a. continuum_anchors
        b. anchor_reflectance   (anchor 1 and anchor 2)
        c. spectral_slope
        d. continuum_removed    (and continuum_level; method from --continuum, default sp.CONTINUUM_REMOVAL)
        e. band_area
        f. band_centre
        g. band_depth
        h. band_width

Prints stats of every step, including the number of spectra with a suspiciously large gap between the
Vis and NIR1 segments, and shows example spectra, the mean spectrum before and after continuum removal and
maps of the parameters. Filtering is slow, so a random sample of spectra is used unless --all is given.

Usage:
    uv run scripts/spectra_analysis/spectral_params.py <2B fits> [--continuum subtract|divide] [--all] [--save]
"""
import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib

BACKEND = matplotlib.get_backend()  # Read before the level 3 imports, which switch to the non-interactive Agg

import matplotlib.pyplot as plt
import numpy as np

from aspect_pipeline.levels.level_3 import spectral_parameters as sp
from aspect_pipeline.levels.level_3.run import prepare_spectra
from aspect_pipeline.levels.level_3.spectral_filtering import filter_spectra
from aspect_pipeline.utils.classes import PreparedSpectra

from common import load_2b, output_dir, pixel_image

# Importing level 3 (modules/control_plots.py) sets the Agg backend and LaTeX text rendering; undo both
matplotlib.rcdefaults()
plt.switch_backend(BACKEND)

GAP_LIMIT = 10.  # Vis/NIR1 gap at 850 nm (%) above which a spectrum is counted as suspicious
GAP_BANDS = 3  # Bands at the end of Vis and the start of NIR1 extrapolated to the gap
GAP_WAVELENGTH = 850.  # Middle of the gap between Vis and NIR1 (nm)


def vis_nir_gap(spectra: PreparedSpectra) -> np.ndarray:
    """Return the jump between the Vis and NIR1 segments at GAP_WAVELENGTH.

    Lines are fitted to the last GAP_BANDS Vis bands and the first GAP_BANDS NIR1 bands and evaluated
    at GAP_WAVELENGTH. A real spectrum is continuous across the gap, so a large jump means the Vis and
    NIR pixels do not see the same surface (e.g. misregistration at a shadow edge).

    Args:
        spectra: Spectra with Vis and NIR1 channels and the overlap bands dropped (filter_spectra without filters).

    Returns:
        NIR1 / Vis - 1 at GAP_WAVELENGTH in percent, shape (n_spectra,).
    """
    vis = np.arange(spectra.channel_bands['Vis'].stop)[-GAP_BANDS:]
    nir1 = np.arange(spectra.channel_bands['NIR1'].start, spectra.channel_bands['NIR1'].stop)[:GAP_BANDS]
    wl, s = spectra.wavelengths, spectra.spectra
    at_gap = [np.polyval(np.polyfit(wl[b], s[:, b].T, 1), GAP_WAVELENGTH) for b in (vis, nir1)]
    return (at_gap[1] / at_gap[0] - 1) * 100


def stats(values: np.ndarray, fmt: str = '.4g') -> str:
    """Return the NaN share and the p5/p25/p50/p75/p95 of the finite values as one line."""
    ok = np.isfinite(values)
    if not np.any(ok):
        return f'all NaN ({len(values)})'
    p = np.percentile(values[ok], [5, 25, 50, 75, 95])
    return f'NaN {np.mean(~ok):5.1%} | p5 {p[0]:{fmt}}  p25 {p[1]:{fmt}}  p50 {p[2]:{fmt}}  p75 {p[3]:{fmt}}  p95 {p[4]:{fmt}}'


def run_steps(wl: np.ndarray, spectra: np.ndarray, gap: np.ndarray, first_nir1: float,
              method: str) -> sp.SpectralParameters:
    """Call the spectral parameter steps in the pipeline order and print the result of each.

    Args:
        wl: Band wavelengths in nm, ascending, shape (n_bands,).
        spectra: Filtered reflectance spectra, shape (n_spectra, n_bands).
        gap: Vis/NIR1 gap of each spectrum in percent, shape (n_spectra,).
        first_nir1: Wavelength of the first NIR1 band in nm.
        method: Continuum removal method, 'subtract' or 'divide'.

    Returns:
        SpectralParameters with the results of every step.
    """
    suspicious = np.abs(gap) > GAP_LIMIT
    print(f'\nSpectral parameters ({len(spectra)} spectra, {len(wl)} bands {wl[0]:g}-{wl[-1]:g} nm)')

    print(f'  a. continuum_anchors   (searched {sp.ANCHOR_1_POS:g} +- {sp.ANCHOR_1_DX:g} and '
          f'{sp.ANCHOR_2_POS:g} +- {sp.ANCHOR_2_DX:g} nm, cut at the data edges)')
    anchor_1, anchor_2 = sp.continuum_anchors(wl, spectra)
    print(f'     anchor 1 [nm]  {stats(anchor_1, ".0f")}')
    print(f'     anchor 2 [nm]  {stats(anchor_2, ".0f")}')
    print(f'     Vis/NIR1 gap at {GAP_WAVELENGTH:g} nm [%]  {stats(gap, "+.1f")}')
    print(f'     suspicious gap (|gap| > {GAP_LIMIT:g} %): {np.count_nonzero(suspicious)} spectra ({np.mean(suspicious):.1%}): '
          f'Vis lower {np.count_nonzero(gap > GAP_LIMIT)}, Vis higher {np.count_nonzero(gap < -GAP_LIMIT)}')
    window = np.flatnonzero(np.abs(wl - sp.ANCHOR_1_POS) <= sp.ANCHOR_1_DX)
    highest_nir1 = wl[window[np.argmax(spectra[:, window], axis=1)]] == first_nir1
    print(f'     highest band of the anchor 1 window is the first NIR1 band ({first_nir1:g} nm): '
          f'{np.count_nonzero(highest_nir1)} spectra ({np.mean(highest_nir1):.1%}), of which suspicious gap '
          f'{np.count_nonzero(highest_nir1 & suspicious)}')
    failed = np.isnan(anchor_1)
    far = ~failed & (anchor_1 > first_nir1 - 25)
    print(f'     anchor 1 failed (NaN): {np.count_nonzero(failed)}, of which highest band {first_nir1:g} nm '
          f'{np.count_nonzero(failed & highest_nir1)} and suspicious gap {np.count_nonzero(failed & suspicious)}')
    print(f'     anchor 1 found next to the first NIR1 band (> {first_nir1 - 25:g} nm): {np.count_nonzero(far)}, of which '
          f'highest band {first_nir1:g} nm {np.count_nonzero(far & highest_nir1)} and suspicious gap {np.count_nonzero(far & suspicious)}')
    print(f'     either sign (suspicious gap or highest band {first_nir1:g} nm): '
          f'{np.count_nonzero(suspicious | highest_nir1)} spectra ({np.mean(suspicious | highest_nir1):.1%})')

    reflectance_1 = sp.anchor_reflectance(wl, spectra, anchor_1)
    reflectance_2 = sp.anchor_reflectance(wl, spectra, anchor_2)
    print(f'  b. anchor_reflectance  anchor 1 {stats(reflectance_1)}')
    print(f'                         anchor 2 {stats(reflectance_2)}')

    slope, const = sp.spectral_slope(anchor_1, reflectance_1, anchor_2, reflectance_2)
    print(f'  c. spectral_slope [reflectance/nm]  {stats(slope)}')

    removed = sp.continuum_removed(wl, spectra, slope, const, reflectance_1, method)
    level = sp.continuum_level(reflectance_1, method)
    if method == 'subtract':
        print('  d. continuum_removed  subtract: spectrum - continuum + reflectance at anchor 1')
    else:
        print('  d. continuum_removed  divide: spectrum / continuum')
    print(f'     NaN with anchors found: {np.count_nonzero(np.any(np.isnan(removed), axis=1) & ~failed)}')

    area, area_bands = sp.band_area(wl, removed, level, anchor_1, anchor_2)
    print(f'  e. band_area [{"reflectance nm" if method == "subtract" else "nm"}]  {stats(area)}')
    print(f'     min {np.nanmin(area):.4g}  mean {np.nanmean(area):.4g}  max {np.nanmax(area):.4g}')
    no_area = np.isnan(area) & np.all(np.isfinite(removed), axis=1)
    print(f'     NaN with continuum found (area <= 0): {np.count_nonzero(no_area)}, of which anchor 1 next to the '
          f'first NIR1 band (> {first_nir1 - 25:g} nm) {np.count_nonzero(no_area & far)}')

    centre = sp.band_centre(wl, removed)
    print(f'  f. band_centre [nm]  {stats(centre, ".1f")}')
    print(f'     NaN with anchors found: {np.count_nonzero(np.isnan(centre) & ~failed)}')

    depth = sp.band_depth(wl, removed, level, centre)
    print(f'  g. band_depth [{"reflectance" if method == "subtract" else "unitless"}]  {stats(depth)}')
    print(f'     NaN with centre found (depth <= 0): {np.count_nonzero(np.isnan(depth) & np.isfinite(centre))}')
    print(f'     min {np.nanmin(depth):.4g}  mean {np.nanmean(depth):.4g}  max {np.nanmax(depth):.4g}')

    width, half_level, left, right = sp.band_width(wl, removed, level, centre, depth)
    with_depth = np.isfinite(depth)
    print(f'  h. band_width [nm]  {stats(width, ".1f")}')
    print(f'     min {np.nanmin(width):.1f}  mean {np.nanmean(width):.1f}  max {np.nanmax(width):.1f}')
    print(f'     NaN with depth found: no left crossing {np.count_nonzero(with_depth & np.isnan(left))}, '
          f'no right crossing {np.count_nonzero(with_depth & np.isnan(right))}')
    print(f'     left crossing [nm]  {stats(left, ".1f")}')
    print(f'     right crossing [nm] {stats(right, ".1f")}')
    print(f'     left crossing in the Vis/NIR1 gap (825-875 nm): {np.count_nonzero((left > 825) & (left < 875))}')

    print(f'\n  Parameters of spectra with a suspicious gap vs the rest (median):')
    for name, values in [('slope', slope), ('centre', centre), ('depth', depth), ('width', width), ('area', area)]:
        print(f'     {name:6s} suspicious {np.nanmedian(values[suspicious]) if np.any(suspicious) else np.nan:10.4g}   '
              f'others {np.nanmedian(values[~suspicious]):10.4g}')

    return sp.SpectralParameters(
        wavelengths=wl, spectra=spectra, anchor_1=anchor_1, anchor_2=anchor_2, reflectance_1=reflectance_1,
        reflectance_2=reflectance_2, slope=slope, const=const, continuum_method=method, removed=removed,
        area=area, area_bands=area_bands,
        centre=centre, depth=depth, width=width, half_level=half_level, left=left, right=right,
    )


def plot_examples(p: sp.SpectralParameters, coords: np.ndarray, gap: np.ndarray) -> plt.Figure:
    """Plot example spectra with their continuum, anchors, band centre and width.

    Args:
        p: Output of run_steps.
        coords: (y, x) pixel of each spectrum.
        gap: Vis/NIR1 gap of each spectrum in percent.

    Returns:
        The figure.
    """
    brightness = np.nanmean(p.spectra, axis=1)
    order = np.argsort(brightness)
    rng = np.random.default_rng(1)

    def pick(mask: np.ndarray) -> int | None:
        return int(rng.choice(np.flatnonzero(mask))) if np.any(mask) else None

    examples = {
        'Brightest': order[-1],
        'Median brightness': order[len(order) // 2],
        'Darkest': order[0],
        f'Vis lower (gap > {GAP_LIMIT:g} %)': pick(gap > GAP_LIMIT),
        f'Vis higher (gap < -{GAP_LIMIT:g} %)': pick(gap < -GAP_LIMIT),
        'Anchor 1 failed': pick(np.isnan(p.anchor_1)),
    }

    fig, axes = plt.subplots(2, 3, figsize=(17, 9), layout='constrained')
    for ax, (name, i) in zip(axes.flat, examples.items()):
        if i is None:
            ax.set_title(f'{name}: none')
            ax.axis('off')
            continue
        wl = p.wavelengths
        ax.plot(wl, p.spectra[i], 'k.-', lw=1, ms=4)
        ax.axvspan(825, 875, color='grey', alpha=0.12)
        if np.isfinite(p.slope[i]):
            ax.plot(wl, p.slope[i] * wl + p.const[i], 'k--', lw=1)
            ax.plot([p.anchor_1[i], p.anchor_2[i]], [p.reflectance_1[i], p.reflectance_2[i]], 'rs', ms=6)
        # After division the continuum-removed spectrum is around 1, so it gets its own axis
        removed_ax = ax if p.continuum_method == 'subtract' else ax.twinx()
        if np.isfinite(p.slope[i]):
            removed_ax.plot(wl, p.removed[i], 'b-', lw=1)
        if np.isfinite(p.centre[i]):
            ax.axvline(p.centre[i], color='C3', ls=':', lw=1.2)
        if np.isfinite(p.width[i]):
            removed_ax.hlines(p.half_level[i], p.left[i], p.right[i], color='C2', lw=2)
        if removed_ax is not ax:
            removed_ax.set_ylabel('Continuum removed (divided)', color='b')
        y, x = coords[i]
        ax.set_title(f'{name}: (y={y}, x={x}), gap {gap[i]:+.1f} %\n'
                     f'slope {p.slope[i]:.2e}, centre {p.centre[i]:.0f} nm, depth {p.depth[i]:.3g}, width {p.width[i]:.0f} nm',
                     fontsize=9)
        ax.set(xlabel='Wavelength [nm]', ylabel='Reflectance')

    handles = [plt.Line2D([], [], color='k', marker='.', label='Filtered spectrum'),
               plt.Line2D([], [], color='k', ls='--', label='Continuum line'),
               plt.Line2D([], [], color='r', marker='s', ls='', label='Anchors'),
               plt.Line2D([], [], color='b', label=f'Continuum removed ({p.continuum_method})'),
               plt.Line2D([], [], color='C3', ls=':', label='Band centre'),
               plt.Line2D([], [], color='C2', lw=2, label='Width at half depth'),
               plt.Rectangle((0, 0), 1, 1, color='grey', alpha=0.3, label='825-875 nm gap')]
    fig.legend(handles=handles, loc='outside lower center', ncol=7)
    return fig


def plot_continuum(p: sp.SpectralParameters) -> plt.Figure:
    """Plot the mean spectrum before and after continuum removal, over the spectra with a continuum.

    Args:
        p: Output of run_steps.

    Returns:
        The figure.
    """
    ok = np.all(np.isfinite(p.removed), axis=1)
    wl = p.wavelengths
    unit = 'reflectance' if p.continuum_method == 'subtract' else 'unitless'
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout='constrained')
    for ax, values, title, ylabel in [
        (axes[0], p.spectra[ok], 'Before continuum removal', 'Reflectance'),
        (axes[1], p.removed[ok], f'After continuum removal ({p.continuum_method})', f'Continuum removed [{unit}]'),
    ]:
        mean, std = np.mean(values, axis=0), np.std(values, axis=0)
        ax.fill_between(wl, mean - std, mean + std, color='C0', alpha=0.2, label='+- 1 std')
        ax.plot(wl, mean, 'k.-', lw=1, ms=4, label='Mean')
        ax.axvspan(825, 875, color='grey', alpha=0.12)
        ax.set(title=title, xlabel='Wavelength [nm]', ylabel=ylabel)
        ax.legend()
    if p.continuum_method == 'subtract':
        axes[1].axhline(np.mean(p.reflectance_1[ok]), color='C3', ls='--', lw=1, label='Mean continuum level')
    else:
        axes[1].axhline(1., color='C3', ls='--', lw=1, label='Continuum level')

    # Band centre and depth of the mean continuum-removed spectrum, with the pipeline functions
    mean_removed = np.mean(p.removed[ok], axis=0)[np.newaxis]
    mean_level = np.array([np.mean(sp.continuum_level(p.reflectance_1[ok], p.continuum_method))])
    centre = sp.band_centre(wl, mean_removed)
    depth = sp.band_depth(wl, mean_removed, mean_level, centre)
    axes[1].vlines(centre, mean_level - depth, mean_level, color='C2', lw=2,
                   label=f'Depth of the mean spectrum {depth[0]:.4g} at {centre[0]:.0f} nm\n'
                         f'(mean of the pixel depths {np.nanmean(p.depth):.4g})')
    axes[1].legend()
    fig.suptitle(f'Mean of {np.count_nonzero(ok)} spectra with a continuum, continuum removal: {p.continuum_method}')
    return fig


def plot_widths(p: sp.SpectralParameters, coords: np.ndarray) -> plt.Figure:
    """Show the width distribution and the spectra with the smallest, mean and largest band width.

    Args:
        p: Output of run_steps.
        coords: (y, x) pixel of each spectrum.

    Returns:
        The figure.
    """
    wl = p.wavelengths
    ok = np.isfinite(p.width)
    mean_width = np.nanmean(p.width)
    examples = {
        'Smallest width': np.nanargmin(p.width),
        'Width nearest the mean': np.nanargmin(np.abs(p.width - mean_width)),
        'Largest width': np.nanargmax(p.width),
    }
    level = sp.continuum_level(p.reflectance_1, p.continuum_method)
    unit = 'reflectance' if p.continuum_method == 'subtract' else 'unitless'

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8), layout='constrained')
    ax = axes[0]
    ax.hist(p.width[ok], bins=60, color='C0')
    for (name, i), colour in zip(examples.items(), ['C1', 'k', 'C3']):
        ax.axvline(p.width[i], color=colour, ls='--', lw=1.2, label=f'{name}: {p.width[i]:.1f} nm')
    ax.set(title=f'Band width of {np.count_nonzero(ok)} spectra (NaN {np.mean(~ok):.1%})',
           xlabel='Width [nm]', ylabel='Spectra')
    ax.legend(fontsize=8)

    for ax, (name, i) in zip(axes[1:], examples.items()):
        ax.plot(wl, p.removed[i], 'b.-', lw=1, ms=4, label='Continuum removed')
        ax.axhline(level[i], color='C3', ls='--', lw=1, label='Continuum level')
        ax.vlines(p.centre[i], level[i] - p.depth[i], level[i], color='C2', lw=1.5, label='Depth')
        ax.hlines(p.half_level[i], p.left[i], p.right[i], color='C1', lw=2, label='Width at half depth')
        ax.plot([p.left[i], p.right[i]], [p.half_level[i]] * 2, 'o', color='C1', ms=5)
        ax.axvspan(825, 875, color='grey', alpha=0.12)
        y, x = coords[i]
        ax.set_title(f'{name}: (y={y}, x={x})\nwidth {p.width[i]:.1f} nm ({p.left[i]:.0f}-{p.right[i]:.0f} nm), '
                     f'depth {p.depth[i]:.3g}', fontsize=9)
        ax.set(xlabel='Wavelength [nm]', ylabel=f'Continuum removed [{unit}]')
    axes[1].legend(fontsize=8)
    fig.suptitle(f'Band width at half depth, continuum removal: {p.continuum_method}')
    return fig


def plot_areas(p: sp.SpectralParameters, coords: np.ndarray) -> plt.Figure:
    """Show the area distribution and the spectra with the smallest, mean and largest band area.

    Args:
        p: Output of run_steps.
        coords: (y, x) pixel of each spectrum.

    Returns:
        The figure.
    """
    wl = p.wavelengths
    ok = np.isfinite(p.area)
    mean_area = np.nanmean(p.area)
    examples = {
        'Smallest area': np.nanargmin(p.area),
        'Area nearest the mean': np.nanargmin(np.abs(p.area - mean_area)),
        'Largest area': np.nanargmax(p.area),
    }
    level = sp.continuum_level(p.reflectance_1, p.continuum_method)
    unit = 'reflectance' if p.continuum_method == 'subtract' else 'unitless'
    area_unit = 'reflectance nm' if p.continuum_method == 'subtract' else 'nm'

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8), layout='constrained')
    ax = axes[0]
    ax.hist(p.area[ok], bins=60, color='C0')
    for (name, i), colour in zip(examples.items(), ['C1', 'k', 'C3']):
        ax.axvline(p.area[i], color=colour, ls='--', lw=1.2, label=f'{name}: {p.area[i]:.4g}')
    ax.set(title=f'Band area of {np.count_nonzero(ok)} spectra (NaN {np.mean(~ok):.1%})',
           xlabel=f'Area [{area_unit}]', ylabel='Spectra')
    ax.legend(fontsize=8)

    for ax, (name, i) in zip(axes[1:], examples.items()):
        start, stop = p.area_bands[i]
        span = slice(start, stop + 1)
        ax.plot(wl, p.removed[i], 'b.-', lw=1, ms=4, label='Continuum removed')
        ax.axhline(level[i], color='C3', ls='--', lw=1, label='Continuum level')
        below = p.removed[i, span] <= level[i]
        ax.fill_between(wl[span], p.removed[i, span], level[i], where=below, interpolate=True,
                        color='C2', alpha=0.35, label='Area (positive)')
        ax.fill_between(wl[span], p.removed[i, span], level[i], where=~below, interpolate=True,
                        color='C3', alpha=0.35, label='Above continuum (negative)')
        ax.axvspan(825, 875, color='grey', alpha=0.12)
        y, x = coords[i]
        ax.set_title(f'{name}: (y={y}, x={x})\narea {p.area[i]:.4g} {area_unit} '
                     f'({wl[start]:.0f}-{wl[stop]:.0f} nm), depth {p.depth[i]:.3g}', fontsize=9)
        ax.set(xlabel='Wavelength [nm]', ylabel=f'Continuum removed [{unit}]')
    axes[1].legend(fontsize=8)
    fig.suptitle(f'Band area, continuum removal: {p.continuum_method}')
    return fig


def plot_mean_parameters(p: sp.SpectralParameters) -> plt.Figure:
    """Plot the mean spectrum with its continuum, continuum-removed spectrum, band depth, width and area.

    The mean is taken over the spectra with a continuum and run through calculate_spectral_parameters, so
    every property shown is that of the mean spectrum. The legend compares them with the median of the pixels.

    Args:
        p: Output of run_steps.

    Returns:
        The figure.
    """
    ok = np.all(np.isfinite(p.removed), axis=1)
    m = sp.calculate_spectral_parameters(p.wavelengths, np.mean(p.spectra[ok], axis=0), p.continuum_method)
    wl, level = m.wavelengths, sp.continuum_level(m.reflectance_1, m.continuum_method)[0]
    area_unit = 'reflectance nm' if m.continuum_method == 'subtract' else 'nm'

    fig, ax = plt.subplots(figsize=(11, 6), layout='constrained')
    ax.plot(wl, m.spectra[0], 'k.-', lw=1, ms=4, label='Mean spectrum')
    ax.plot(wl, m.slope[0] * wl + m.const[0], 'k--', lw=1,
            label=f'Continuum, slope {m.slope[0]:.3g} reflectance/nm (pixels {np.nanmedian(p.slope):.3g})')
    ax.plot([m.anchor_1[0], m.anchor_2[0]], [m.reflectance_1[0], m.reflectance_2[0]], 'rs', ms=6,
            label=f'Anchors {m.anchor_1[0]:.0f} and {m.anchor_2[0]:.0f} nm')
    ax.axvspan(825, 875, color='grey', alpha=0.12)
    ax.set(xlabel='Wavelength [nm]', ylabel='Reflectance')

    # After division the continuum-removed spectrum is around 1, so it gets its own axis
    rax = ax if m.continuum_method == 'subtract' else ax.twinx()
    removed = m.removed[0]
    start, stop = m.area_bands[0]
    span = slice(start, stop + 1)
    rax.plot(wl, removed, 'b.-', lw=1, ms=4, label=f'Continuum removed ({m.continuum_method})')
    rax.axhline(level, color='C3', ls=':', lw=1, label='Continuum level')
    rax.fill_between(wl[span], removed[span], level, where=removed[span] <= level, interpolate=True,
                     color='C2', alpha=0.25,
                     label=f'Area {m.area[0]:.4g} {area_unit} (pixels {np.nanmedian(p.area):.4g})')
    rax.vlines(m.centre[0], level - m.depth[0], level, color='C2', lw=2,
               label=f'Depth {m.depth[0]:.4g} at centre {m.centre[0]:.0f} nm '
                     f'(pixels {np.nanmedian(p.depth):.4g}, {np.nanmedian(p.centre):.0f} nm)')
    rax.hlines(m.half_level[0], m.left[0], m.right[0], color='C1', lw=2,
               label=f'Width {m.width[0]:.0f} nm, {m.left[0]:.0f}-{m.right[0]:.0f} nm '
                     f'(pixels {np.nanmedian(p.width):.0f} nm)')
    if rax is not ax:
        rax.set_ylabel('Continuum removed [unitless]', color='b')

    handles = ax.get_legend_handles_labels()
    if rax is not ax:
        handles = [a + b for a, b in zip(handles, rax.get_legend_handles_labels())]
    ax.legend(*handles, fontsize=8, loc='lower right')
    ax.set_title(f'Spectral parameters of the mean of {np.count_nonzero(ok)} spectra '
                 f'(continuum removal: {m.continuum_method}); pixel values in brackets are medians')
    return fig


def plot_maps(p: sp.SpectralParameters, coords: np.ndarray, gap: np.ndarray, shape: tuple[int, int]) -> plt.Figure:
    """Show the parameters and the Vis/NIR1 gap as maps of the analysed pixels.

    Args:
        p: Output of run_steps.
        coords: (y, x) pixel of each spectrum.
        gap: Vis/NIR1 gap of each spectrum in percent.
        shape: (height, width) of the image in pixels.

    Returns:
        The figure.
    """
    layers = [(label, values) for (_, label), values
              in zip(sp.spectral_parameter_layers(p.continuum_method), p.layers().T)]
    layers.append((f'Vis/NIR1 gap [%] (|gap| > {GAP_LIMIT:g} flagged)', gap))
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), layout='constrained')
    for ax, (name, values) in zip(axes.flat, layers):
        image = pixel_image(values, coords, shape)
        if name.startswith('Vis'):
            im = ax.imshow(image, cmap='RdBu_r', vmin=-30, vmax=30)
        else:
            lo, hi = np.nanpercentile(values, [2, 98]) if np.any(np.isfinite(values)) else (0, 1)
            im = ax.imshow(image, cmap='viridis', vmin=lo, vmax=hi)
        ax.set_title(f'{name} (NaN {np.mean(np.isnan(values)):.1%})', fontsize=10)
        ax.set_xlim(coords[:, 1].min() - 5, coords[:, 1].max() + 5)
        ax.set_ylim(coords[:, 0].max() + 5, coords[:, 0].min() - 5)
        ax.axis('off')
        fig.colorbar(im, ax=ax, shrink=0.8)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('fits', type=Path, help='Level 2B FITS file')
    parser.add_argument('--z-thresh', type=float, default=1.0, help='Outlier threshold (cfg.analysis.z_thresh)')
    parser.add_argument('--z-factor', type=float, default=1.0, help='Denoising factor (cfg.analysis.z_factor)')
    parser.add_argument('--continuum', choices=sp.CONTINUUM_METHODS, default=sp.CONTINUUM_REMOVAL,
                        help='Continuum removal method (default: the pipeline default)')
    parser.add_argument('--sample', type=int, default=20000, help='Number of random spectra to filter and analyse')
    parser.add_argument('--all', action='store_true', help='Analyse every spectrum (filtering takes about 3 min per image)')
    parser.add_argument('--save', action='store_true', help='Save the figures to output/<2B file stem>/ instead of showing them')
    args = parser.parse_args()

    print("Loading the file and preparing the spectra..")
    data = load_2b(args.fits)
    prepared = prepare_spectra(data)
    n = len(prepared.spectra)
    if args.all or args.sample >= n:
        idx = np.arange(n)
    else:
        idx = np.sort(np.random.default_rng(0).choice(n, args.sample, replace=False))
    print(f'\n{n} spectra extracted, analysing {len(idx)}')
    sample = replace(prepared, spectra=prepared.spectra[idx], coords=prepared.coords[idx])
    filtered = filter_spectra(sample, True, args.z_thresh, args.z_factor)

    # The gap is measured before filtering, which smooths Vis and NIR1 across the gap
    gap = vis_nir_gap(filter_spectra(sample, False, args.z_thresh, args.z_factor))
    first_nir1 = filtered.wavelengths[filtered.channel_bands['NIR1'].start]
    p = run_steps(filtered.wavelengths, filtered.spectra, gap, first_nir1, args.continuum)

    figs = {
        'spectral_params_examples': plot_examples(p, filtered.coords, gap),
        f'spectral_params_continuum_{args.continuum}': plot_continuum(p),
        f'spectral_params_width_{args.continuum}': plot_widths(p, filtered.coords),
        f'spectral_params_area_{args.continuum}': plot_areas(p, filtered.coords),
        f'spectral_params_mean_{args.continuum}': plot_mean_parameters(p),
        'spectral_params_maps': plot_maps(p, filtered.coords, gap, prepared.image_shape),
    }
    if args.save:
        out = output_dir(args.fits)
        for name, fig in figs.items():
            fig.savefig(out / f'{name}.png', dpi=120)
        print(f'\nFigures saved to {out}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
