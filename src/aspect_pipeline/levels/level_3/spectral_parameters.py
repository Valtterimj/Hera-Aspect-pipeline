"""
Level 3 spectral parameters of the Vis-NIR spectra: spectral slope and band I centre, depth, width and area.

Each parameter has its own function, and every function works on all spectra at once (arrays of shape
(n_spectra, n_bands) on one shared wavelength grid). calculate_spectral_parameters runs them in order:

    1. continuum_anchors    local reflectance maxima near 680 and 1500 nm
    2. anchor_reflectance   reflectance at the anchors (cubic interpolation)
    3. spectral_slope       slope and constant of the continuum line through the anchors
    4. continuum_removed    spectrum - continuum line + reflectance at anchor 1 (CONTINUUM_REMOVAL 'subtract'),
                            or spectrum / continuum line ('divide')
    5. band_area            integral of (continuum level - continuum removed) between the anchors, NaN if <= 0
    6. band_centre          local minimum of the continuum-removed spectrum near 1000 nm
    7. band_depth           continuum level - continuum-removed spectrum at the band centre
    8. band_width           full width at half depth of the continuum-removed spectrum, crossings searched
                            outward from the centre

The continuum level of the continuum-removed spectrum is the reflectance at anchor 1 after subtraction and 1
after division.

A spectrum gets NaN from the first step that fails and in every later step that depends on it.

This first version reproduces calc_spect_params of modules/BAR_BC_method.py, including its known issues,
so that the definitions can then be fixed one function at a time.
"""
import logging
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import make_interp_spline

logger = logging.getLogger(__name__)

# Continuum maxima are searched within POS +- DX, cut at the edges of the data
ANCHOR_1_POS = 680.  # Continuum maximum 1 (nm)
ANCHOR_1_DX = 200.  # (nm)
ANCHOR_2_POS = 1500.  # Continuum maximum 2 (nm)
ANCHOR_2_DX = 200.  # (nm)
BAND_I_POS = 1000.  # Band I centre (nm)
BAND_I_DX = 250.  # (nm)
FIT_POINTS = 2  # Bands on each side of the extreme used in the parabola fit
FIT_RTOL = 2.  # The parabola vertex is used if it is within this many band steps of the extreme band
CONTINUUM_REMOVAL = 'subtract'  # Default continuum removal method: 'subtract' or 'divide'
CONTINUUM_METHODS = ('subtract', 'divide')

def spectral_parameter_layers(method: str = CONTINUUM_REMOVAL) -> list[tuple[str, str]]:
    """Return the (name, label) of each layer of SpectralParameters.layers, with the units of the method.

    Args:
        method: Continuum removal method, 'subtract' or 'divide'. Depth and area units depend on it.

    Returns:
        (name, label with unit) of the slope, band I centre, depth, width and area layers.

    Raises:
        ValueError: If method is not 'subtract' or 'divide'.
    """
    if method not in CONTINUUM_METHODS:
        raise ValueError(f"method must be one of {CONTINUUM_METHODS}, got {method!r}")
    if method == 'subtract':
        depth, area = 'Band I depth [reflectance]', 'Band I area [reflectance nm]'
    else:
        depth, area = 'Band I relative depth [unitless]', 'Band I area [nm]'
    return [
        ('SLOPE', 'Spectral slope [reflectance/nm]'),
        ('BIC', 'Band I center [nm]'),
        ('BID', depth),
        ('BIW', 'Band I width [nm]'),
        ('BIAR', area),
    ]


@dataclass
class SpectralParameters:
    """Spectral parameters of each spectrum and the intermediate results of each step.

    Arrays have shape (n_spectra,) unless noted; NaN where a step failed.

    Attributes:
        wavelengths: Band wavelengths in nm, ascending, shape (n_bands,).
        spectra: Reflectance spectra, shape (n_spectra, n_bands).
        anchor_1: Continuum anchor 1 in nm.
        anchor_2: Continuum anchor 2 in nm.
        reflectance_1: Reflectance at anchor 1.
        reflectance_2: Reflectance at anchor 2.
        slope: Slope of the continuum line in reflectance/nm.
        const: Constant of the continuum line in reflectance.
        continuum_method: Continuum removal method, 'subtract' or 'divide'.
        removed: Continuum-removed spectra, shape (n_spectra, n_bands); in reflectance after subtraction,
            unitless after division.
        area: Band I area in reflectance nm after subtraction, in nm after division.
        area_bands: First and last band index of the area integral, shape (n_spectra, 2), -1 if not calculated.
        centre: Band I centre in nm.
        depth: Band I depth, in reflectance after subtraction and unitless after division.
        width: Band I full width at half depth in nm.
        half_level: Half-depth level of the continuum-removed spectrum (same unit as removed).
        left: Short-wavelength half-depth crossing in nm.
        right: Long-wavelength half-depth crossing in nm.
    """
    wavelengths: np.ndarray
    spectra: np.ndarray
    anchor_1: np.ndarray
    anchor_2: np.ndarray
    reflectance_1: np.ndarray
    reflectance_2: np.ndarray
    slope: np.ndarray
    const: np.ndarray
    continuum_method: str
    removed: np.ndarray
    area: np.ndarray
    area_bands: np.ndarray
    centre: np.ndarray
    depth: np.ndarray
    width: np.ndarray
    half_level: np.ndarray
    left: np.ndarray
    right: np.ndarray

    def layers(self) -> np.ndarray:
        """Return the parameters in the order of spectral_parameter_layers.

        Returns:
            Array of shape (n_spectra, 5): slope (reflectance/nm), band I centre (nm), depth
            (reflectance after subtraction, unitless after division), width (nm) and area (reflectance nm after subtraction, nm after division).
        """
        return np.column_stack([self.slope, self.centre, self.depth, self.width, self.area])


def local_extreme(kind: str, wavelengths: np.ndarray, values: np.ndarray, x0: float, dx: float) -> np.ndarray:
    """Find the local maximum or minimum of each spectrum within x0 +- dx, refined by a parabola fit.

    Same method as modules/utilities.my_argextreme with n_points=FIT_POINTS: the extreme band in the window,
    a parabola fitted to it and FIT_POINTS bands on each side (standardised, numpy least squares), and the
    vertex used if it is within FIT_RTOL band steps of the extreme band, else the extreme band itself.
    Spectra sharing the same extreme band are fitted together.

    Args:
        kind: 'max' or 'min'.
        wavelengths: Band wavelengths in nm, ascending, shape (n_bands,).
        values: Spectra, shape (n_spectra, n_bands).
        x0: Centre of the search window in nm.
        dx: Half-width of the search window in nm.

    Returns:
        Wavelength of the extreme in nm, shape (n_spectra,). NaN if the window holds no bands or the fit
        points are constant.

    Raises:
        ValueError: If kind is not 'max' or 'min'.
    """
    if kind not in ('max', 'min'):
        raise ValueError(f"kind must be 'max' or 'min', got {kind!r}")
    result = np.full(len(values), np.nan)
    window = np.flatnonzero((x0 - dx <= wavelengths) & (wavelengths <= x0 + dx))
    if len(window) == 0:
        return result

    in_window = values[:, window]
    extreme_band = window[np.argmax(in_window, axis=1) if kind == 'max' else np.argmin(in_window, axis=1)]

    for band in np.unique(extreme_band):
        rows = np.flatnonzero(extreme_band == band)
        start, stop = max(band - FIT_POINTS, 0), band + FIT_POINTS + 1
        x = wavelengths[start:stop]
        if len(x) < 3:
            result[rows] = wavelengths[band]
            continue

        y = values[rows, start:stop]
        y_std = np.std(y, axis=1, ddof=1)
        fittable = y_std > 0
        rows, y, y_std = rows[fittable], y[fittable], y_std[fittable]
        if len(rows) == 0:
            continue

        x_mean, x_std = np.mean(x), np.std(x, ddof=1)
        y_fit = (y - np.mean(y, axis=1, keepdims=True)) / y_std[:, np.newaxis]
        coeffs = np.polyfit((x - x_mean) / x_std, y_fit.T, 2)
        vertex = -coeffs[1] / (2. * coeffs[0]) * x_std + x_mean
        near = np.abs(vertex - wavelengths[band]) <= FIT_RTOL * np.mean(np.diff(x))
        result[rows] = np.where(near, vertex, wavelengths[band])
    return result


def interpolate_at(wavelengths: np.ndarray, spectra: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Interpolate each spectrum at its own wavelength (cubic, or linear with 3 bands or fewer).

    Same values as scipy interp1d(kind=gimme_kind(wavelengths)) of each spectrum, used by calc_spect_params.

    Args:
        wavelengths: Band wavelengths in nm, ascending, shape (n_bands,).
        spectra: Spectra, shape (n_spectra, n_bands).
        positions: Wavelength in nm for each spectrum, shape (n_spectra,), within the band range or NaN.

    Returns:
        Interpolated value of each spectrum, shape (n_spectra,); NaN where the position is NaN.
    """
    result = np.full(len(spectra), np.nan)
    valid = np.isfinite(positions)
    # The spline is linear in the data, so the weights of each band at a position apply to every spectrum
    spline = make_interp_spline(wavelengths, np.eye(len(wavelengths)), k=3 if len(wavelengths) > 3 else 1)
    weights = spline(positions[valid])
    result[valid] = np.sum(weights * spectra[valid], axis=1)
    return result


def continuum_anchors(wavelengths: np.ndarray, spectra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find the two continuum anchors, the local reflectance maxima near ANCHOR_1_POS and ANCHOR_2_POS.

    An anchor on or outside its search window is NaN, and so is the other anchor of the spectrum. Anchors
    beyond the data are moved to the first or last band.

    Args:
        wavelengths: Band wavelengths in nm, ascending, shape (n_bands,).
        spectra: Reflectance spectra, shape (n_spectra, n_bands).

    Returns:
        Anchor 1 and anchor 2 in nm, each of shape (n_spectra,).
    """
    anchor_1 = local_extreme('max', wavelengths, spectra, ANCHOR_1_POS, ANCHOR_1_DX)
    anchor_2 = local_extreme('max', wavelengths, spectra, ANCHOR_2_POS, ANCHOR_2_DX)
    anchor_1[np.abs(anchor_1 - ANCHOR_1_POS) >= ANCHOR_1_DX] = np.nan
    anchor_2[np.abs(anchor_2 - ANCHOR_2_POS) >= ANCHOR_2_DX] = np.nan

    failed = np.isnan(anchor_1) | np.isnan(anchor_2)
    anchor_1[failed] = np.nan
    anchor_2[failed] = np.nan
    return np.maximum(anchor_1, wavelengths[0]), np.minimum(anchor_2, wavelengths[-1])


def anchor_reflectance(wavelengths: np.ndarray, spectra: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Return the reflectance of each spectrum at its anchor.

    Args:
        wavelengths: Band wavelengths in nm, ascending, shape (n_bands,).
        spectra: Reflectance spectra, shape (n_spectra, n_bands).
        anchor: Anchor of each spectrum in nm, shape (n_spectra,).

    Returns:
        Reflectance at the anchor, shape (n_spectra,).
    """
    return interpolate_at(wavelengths, spectra, anchor)


def spectral_slope(anchor_1: np.ndarray, reflectance_1: np.ndarray,
                   anchor_2: np.ndarray, reflectance_2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the slope and constant of the continuum line through the two anchors.

    Args:
        anchor_1: Anchor 1 in nm, shape (n_spectra,).
        reflectance_1: Reflectance at anchor 1.
        anchor_2: Anchor 2 in nm.
        reflectance_2: Reflectance at anchor 2.

    Returns:
        Slope in reflectance/nm and constant in reflectance, each of shape (n_spectra,).
    """
    slope = (reflectance_1 - reflectance_2) / (anchor_1 - anchor_2)
    const = (anchor_1 * reflectance_2 - anchor_2 * reflectance_1) / (anchor_1 - anchor_2)
    return slope, const


def continuum_removed(wavelengths: np.ndarray, spectra: np.ndarray, slope: np.ndarray, const: np.ndarray,
                      reflectance_1: np.ndarray, method: str = CONTINUUM_REMOVAL) -> np.ndarray:
    """Remove the continuum line from each spectrum, by subtraction or division.

    'subtract': spectrum - continuum line + reflectance at anchor 1, so the continuum level is the reflectance
    at anchor 1. 'divide': spectrum / continuum line, so the continuum level is 1; NaN for a spectrum whose
    continuum line is zero or negative in any band.

    Args:
        wavelengths: Band wavelengths in nm, ascending, shape (n_bands,).
        spectra: Reflectance spectra, shape (n_spectra, n_bands).
        slope: Continuum slope in reflectance/nm, shape (n_spectra,).
        const: Continuum constant in reflectance, shape (n_spectra,).
        reflectance_1: Reflectance at anchor 1, shape (n_spectra,). Used by 'subtract' only.
        method: 'subtract' or 'divide'.

    Returns:
        Continuum-removed spectra, shape (n_spectra, n_bands): in reflectance after subtraction, unitless
        after division.

    Raises:
        ValueError: If method is not 'subtract' or 'divide'.
    """
    if method not in CONTINUUM_METHODS:
        raise ValueError(f"method must be one of {CONTINUUM_METHODS}, got {method!r}")
    line = slope[:, np.newaxis] * wavelengths + const[:, np.newaxis]
    if method == 'subtract':
        return spectra - line + reflectance_1[:, np.newaxis]

    removed = np.full(spectra.shape, np.nan)
    positive = np.all(line > 0, axis=1)  # False also for a NaN line
    removed[positive] = spectra[positive] / line[positive]
    return removed


def continuum_level(reflectance_1: np.ndarray, method: str = CONTINUUM_REMOVAL) -> np.ndarray:
    """Return the continuum level of the continuum-removed spectra, the reference for band area and width.

    Args:
        reflectance_1: Reflectance at anchor 1, shape (n_spectra,).
        method: Continuum removal method, 'subtract' or 'divide'.

    Returns:
        Continuum level, shape (n_spectra,): the reflectance at anchor 1 after subtraction, 1 (unitless)
        after division, NaN where reflectance_1 is NaN.

    Raises:
        ValueError: If method is not 'subtract' or 'divide'.
    """
    if method not in CONTINUUM_METHODS:
        raise ValueError(f"method must be one of {CONTINUUM_METHODS}, got {method!r}")
    if method == 'subtract':
        return reflectance_1
    return np.where(np.isfinite(reflectance_1), 1., np.nan)


def band_area(wavelengths: np.ndarray, removed: np.ndarray, level: np.ndarray,
              anchor_1: np.ndarray, anchor_2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the continuum level minus the continuum-removed spectrum between the bands nearest the anchors.

    Args:
        wavelengths: Band wavelengths in nm, ascending, shape (n_bands,).
        removed: Continuum-removed spectra, shape (n_spectra, n_bands).
        level: Continuum level of the continuum-removed spectra (continuum_level), shape (n_spectra,).
        anchor_1: Anchor 1 in nm, shape (n_spectra,).
        anchor_2: Anchor 2 in nm, shape (n_spectra,).

    Parts of the spectrum above the continuum count as negative area, so noise around the continuum cancels.

    Returns:
        Band area, shape (n_spectra,), in reflectance nm after subtraction and nm after division; NaN where
        the area is zero or negative (no band below the continuum). Also the first and last band of the
        integral, shape (n_spectra, 2), -1 where not calculated.
    """
    area = np.full(len(removed), np.nan)
    bands = np.full((len(removed), 2), -1)
    valid = np.isfinite(anchor_1) & np.isfinite(anchor_2) & np.isfinite(level)
    if not np.any(valid):
        return area, bands

    start = np.argmin(np.abs(wavelengths - anchor_1[valid, np.newaxis]), axis=1)
    stop = np.argmin(np.abs(wavelengths - anchor_2[valid, np.newaxis]), axis=1)
    depth = level[valid, np.newaxis] - removed[valid]
    # Trapezoids between consecutive bands, kept where both bands are within start..stop
    k = np.arange(len(wavelengths) - 1)
    inside = (k >= start[:, np.newaxis]) & (k + 1 <= stop[:, np.newaxis])
    trapezoids = np.diff(wavelengths) * (depth[:, 1:] + depth[:, :-1]) / 2.0
    area[valid] = np.sum(np.where(inside, trapezoids, 0.), axis=1)
    area[~(area > 0)] = np.nan
    bands[valid] = np.column_stack([start, stop])
    return area, bands


def band_centre(wavelengths: np.ndarray, removed: np.ndarray) -> np.ndarray:
    """Find the band I centre, the local minimum of the continuum-removed spectrum near BAND_I_POS.

    Args:
        wavelengths: Band wavelengths in nm, ascending, shape (n_bands,).
        removed: Continuum-removed spectra in reflectance, shape (n_spectra, n_bands).

    Returns:
        Band centre in nm, shape (n_spectra,); NaN on or outside the search window.
    """
    centre = np.full(len(removed), np.nan)
    valid = np.all(np.isfinite(removed), axis=1)
    centre[valid] = local_extreme('min', wavelengths, removed[valid], BAND_I_POS, BAND_I_DX)
    centre[np.abs(centre - BAND_I_POS) >= BAND_I_DX] = np.nan
    return centre


def band_depth(wavelengths: np.ndarray, removed: np.ndarray, level: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Return the continuum level minus the continuum-removed spectrum at the band centre (cubic interpolation).

    After subtraction this is the continuum line minus the spectrum at the centre; after division it is the
    relative band depth 1 - spectrum / continuum line at the centre.

    Args:
        wavelengths: Band wavelengths in nm, ascending, shape (n_bands,).
        removed: Continuum-removed spectra, shape (n_spectra, n_bands).
        level: Continuum level of the continuum-removed spectra (continuum_level), shape (n_spectra,).
        centre: Band centre in nm, shape (n_spectra,).

    Returns:
        Band depth, shape (n_spectra,), in reflectance after subtraction and unitless after division; NaN
        where the depth is zero or negative (no band).
    """
    depth = level - interpolate_at(wavelengths, removed, centre)
    depth[~(depth > 0)] = np.nan
    return depth


def half_depth_crossing(wavelengths: np.ndarray, removed: np.ndarray, centre: np.ndarray, bottom: np.ndarray,
                        half_level: np.ndarray, side: str) -> np.ndarray:
    """Find where the continuum-removed spectrum rises back to the half-depth level on one side of the centre.

    The search goes outward from the centre: the outer point is the band nearest the centre on that side at or
    above the half level, the inner point the next band towards the centre (or the band bottom at the centre,
    if there is no band in between). Every inner point is below the half level, so the crossing is the linear
    interpolation between the two; a band exactly on the half level is the crossing itself.

    Args:
        wavelengths: Band wavelengths in nm, ascending, shape (n_bands,).
        removed: Continuum-removed spectra, shape (n_spectra, n_bands).
        centre: Band centre in nm, shape (n_spectra,), finite.
        bottom: Continuum-removed spectrum at the centre (continuum level - depth), shape (n_spectra,).
        half_level: Half-depth level, shape (n_spectra,), above bottom.
        side: 'left' or 'right'.

    Returns:
        Crossing wavelength in nm, shape (n_spectra,); NaN where the spectrum does not reach the half level
        on that side within the data.

    Raises:
        ValueError: If side is not 'left' or 'right'.
    """
    if side not in ('left', 'right'):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    n_bands = len(wavelengths)
    rows = np.arange(len(removed))
    on_side = wavelengths < centre[:, np.newaxis] if side == 'left' else wavelengths > centre[:, np.newaxis]
    candidates = on_side & (removed >= half_level[:, np.newaxis])
    found = np.any(candidates, axis=1)

    if side == 'left':
        outer = n_bands - 1 - np.argmax(candidates[:, ::-1], axis=1)  # Last candidate, nearest the centre
        inner = np.minimum(outer + 1, n_bands - 1)
    else:
        outer = np.argmax(candidates, axis=1)  # First candidate, nearest the centre
        inner = np.maximum(outer - 1, 0)
    inner_is_band = on_side[rows, inner] & (inner != outer)
    inner_wl = np.where(inner_is_band, wavelengths[inner], centre)
    inner_value = np.where(inner_is_band, removed[rows, inner], bottom)

    outer_wl, outer_value = wavelengths[outer], removed[rows, outer]
    with np.errstate(divide='ignore', invalid='ignore'):  # Only in rows without a crossing, set to NaN below
        k = (half_level - outer_value) / (inner_value - outer_value)
    return np.where(found, outer_wl + k * (inner_wl - outer_wl), np.nan)


def band_width(wavelengths: np.ndarray, removed: np.ndarray, level: np.ndarray, centre: np.ndarray,
               depth: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the full width at half depth of the continuum-removed spectrum around the band centre.

    The half-depth level is the continuum level - depth / 2. The left and right crossings are found by
    half_depth_crossing, searching outward from the centre.

    Args:
        wavelengths: Band wavelengths in nm, ascending, shape (n_bands,).
        removed: Continuum-removed spectra, shape (n_spectra, n_bands).
        level: Continuum level of the continuum-removed spectra (continuum_level), shape (n_spectra,).
        centre: Band centre in nm, shape (n_spectra,).
        depth: Band depth (band_depth), same unit as removed, shape (n_spectra,).

    Returns:
        Width in nm, half-depth level (same unit as removed), and the left and right crossings in nm, each of
        shape (n_spectra,). The width is NaN where the centre or depth is NaN or a crossing is missing.
    """
    n = len(removed)
    width, half_level, left, right = (np.full(n, np.nan) for _ in range(4))
    valid = np.isfinite(centre) & np.isfinite(level) & np.isfinite(depth)
    if not np.any(valid):
        return width, half_level, left, right

    cs, c = removed[valid], centre[valid]
    bottom = level[valid] - depth[valid]
    half = level[valid] - depth[valid] / 2
    left_wl = half_depth_crossing(wavelengths, cs, c, bottom, half, 'left')
    right_wl = half_depth_crossing(wavelengths, cs, c, bottom, half, 'right')

    half_level[valid] = half
    left[valid] = left_wl
    right[valid] = right_wl
    width[valid] = right_wl - left_wl
    return width, half_level, left, right


def calculate_spectral_parameters(wavelengths: np.ndarray, spectra: np.ndarray,
                                  continuum_method: str = CONTINUUM_REMOVAL) -> SpectralParameters:
    """Calculate the spectral slope and band I parameters of each spectrum.

    Args:
        wavelengths: Band wavelengths in nm (or um, converted when all are below 100), shape (n_bands,).
        spectra: Reflectance spectra, shape (n_spectra, n_bands) or (n_bands,).
        continuum_method: Continuum removal method, 'subtract' or 'divide'.

    Returns:
        SpectralParameters with the parameters and intermediate results, sorted by wavelength.

    Raises:
        ValueError: If continuum_method is not 'subtract' or 'divide'.
    """
    wavelengths = np.asarray(wavelengths, dtype=float)
    spectra = np.reshape(np.asarray(spectra, dtype=float), (-1, len(wavelengths)))
    order = np.argsort(wavelengths)
    wavelengths, spectra = wavelengths[order], spectra[:, order]
    if np.max(wavelengths) < 100.:  # most likely in um
        logger.info('Converting wavelengths from um to nm')
        wavelengths = wavelengths * 1000.

    anchor_1, anchor_2 = continuum_anchors(wavelengths, spectra)
    reflectance_1 = anchor_reflectance(wavelengths, spectra, anchor_1)
    reflectance_2 = anchor_reflectance(wavelengths, spectra, anchor_2)
    slope, const = spectral_slope(anchor_1, reflectance_1, anchor_2, reflectance_2)
    removed = continuum_removed(wavelengths, spectra, slope, const, reflectance_1, continuum_method)
    level = continuum_level(reflectance_1, continuum_method)
    area, area_bands = band_area(wavelengths, removed, level, anchor_1, anchor_2)
    centre = band_centre(wavelengths, removed)
    depth = band_depth(wavelengths, removed, level, centre)
    width, half_level, left, right = band_width(wavelengths, removed, level, centre, depth)

    return SpectralParameters(
        wavelengths=wavelengths, spectra=spectra, anchor_1=anchor_1, anchor_2=anchor_2,
        reflectance_1=reflectance_1, reflectance_2=reflectance_2, slope=slope, const=const,
        continuum_method=continuum_method, removed=removed,
        area=area, area_bands=area_bands, centre=centre, depth=depth, width=width, half_level=half_level,
        left=left, right=right,
    )
