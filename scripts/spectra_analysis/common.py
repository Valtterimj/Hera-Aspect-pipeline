"""
Shared loading for the level 3 spectra analysis scripts.

Runs the pipeline's own load_level_2, prepare_spectra and filter_spectra on a level 2B file, so the
analysis checks the code that the pipeline runs. The filtered spectra are cached as .npz next to the
figures, because filtering a full image takes minutes.

Outputs of a 2B file go to scripts/spectra_analysis/output/<2B file stem>/.
"""
import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from aspect_pipeline.levels.level_3.run import load_level_2, prepare_spectra
from aspect_pipeline.levels.level_3.spectral_filtering import filter_spectra
from aspect_pipeline.utils.classes import Level2Data, PreparedSpectra
from aspect_pipeline.utils.utilities import CHANNELS, parse_filename

logger = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).resolve().parent
CHANNEL_COLOURS = {'Vis': '#2a7ab9', 'NIR1': '#d9822b', 'NIR2': '#c0392b', 'SWIR': '#7d3c98'}


@dataclass
class SpectraSet:
    """Level 2B data and the spectra of each level 3 preparation step.

    Attributes:
        data: Loaded level 2B data.
        prepared: Extracted asteroid spectra, NIR1/NIR2 overlap band kept (reflectance).
        unfiltered: Overlap band dropped only, as with data_filtering False (reflectance).
        filtered: Segments connected, outliers removed and denoised, as with data_filtering True (reflectance).
    """
    data: Level2Data
    prepared: PreparedSpectra
    unfiltered: PreparedSpectra
    filtered: PreparedSpectra


def output_dir(fits_path: Path, stage: str | None = None) -> Path:
    """Return (and create) the output folder of a 2B file, optionally a stage subfolder.

    Args:
        fits_path: Path to the level 2B FITS file.
        stage: Stage subfolder name, e.g. 'stage_a'.

    Returns:
        Path to the folder.
    """
    out = SCRIPT_DIR / 'output' / Path(fits_path).stem
    if stage:
        out = out / stage
    out.mkdir(parents=True, exist_ok=True)
    return out


def channels_from_filename(fits_path: Path) -> list[str]:
    """Read the channels from the subunit of a 2B file name, e.g. 'vis_nir1_nir2'.

    Args:
        fits_path: Path to the level 2B FITS file.

    Returns:
        Channel names in pipeline spelling ('Vis', 'NIR1', ...).

    Raises:
        ValueError: If the subunit holds an unknown channel.
    """
    by_lower = {ch.lower(): ch for ch in CHANNELS}
    channels = []
    for part in parse_filename(Path(fits_path).name).subunit.split('_'):
        if part not in by_lower:
            raise ValueError(f"Unknown channel '{part}' in file name {Path(fits_path).name}")
        channels.append(by_lower[part])
    return channels


def load_2b(fits_path: Path) -> Level2Data:
    """Load a level 2B file with the pipeline's load_level_2.

    load_level_2 only reads cfg.run.input_dir and cfg.pipeline.channels, so a minimal stand-in
    config is passed instead of a full Config.

    Args:
        fits_path: Path to the level 2B FITS file.

    Returns:
        Level2Data of the file.
    """
    fits_path = Path(fits_path)
    cfg = SimpleNamespace(
        run=SimpleNamespace(input_dir=fits_path.parent),
        pipeline=SimpleNamespace(channels=channels_from_filename(fits_path)),
    )
    data = load_level_2(cfg)
    if data.path.resolve() != fits_path.resolve():
        raise ValueError(f"load_level_2 picked {data.path}, not the requested {fits_path}")
    return data


def _cache_path(fits_path: Path, z_thresh: float, z_factor: float) -> Path:
    return output_dir(fits_path) / f'filtered_zthresh{z_thresh:g}_zfactor{z_factor:g}.npz'


def _save_cache(path: Path, fits_path: Path, filtered: PreparedSpectra) -> None:
    meta = {
        'source': str(Path(fits_path).resolve()),
        'source_mtime': Path(fits_path).stat().st_mtime,
        'channel_bands': {ch: [s.start, s.stop] for ch, s in filtered.channel_bands.items()},
        'frames': filtered.frames,
    }
    np.savez(path, spectra=filtered.spectra, wavelengths=filtered.wavelengths, coords=filtered.coords, meta=json.dumps(meta))


def _load_cache(path: Path, fits_path: Path, prepared: PreparedSpectra) -> PreparedSpectra | None:
    if not path.exists():
        return None
    with np.load(path) as npz:
        meta = json.loads(str(npz['meta']))
        if meta['source_mtime'] != Path(fits_path).stat().st_mtime or not np.array_equal(npz['coords'], prepared.coords):
            logger.info(f'Cache {path.name} is out of date, filtering again')
            return None
        return replace(
            prepared,
            spectra=npz['spectra'],
            wavelengths=npz['wavelengths'],
            channel_bands={ch: slice(*se) for ch, se in meta['channel_bands'].items()},
            frames=meta['frames'],
        )


def load_spectra(fits_path: Path, z_thresh: float, z_factor: float, use_cache: bool = True) -> SpectraSet:
    """Load a 2B file and run the level 3 extraction and filtering on it.

    Args:
        fits_path: Path to the level 2B FITS file.
        z_thresh: Outlier threshold passed to filter_spectra (cfg.analysis.z_thresh).
        z_factor: Denoising factor passed to filter_spectra (cfg.analysis.z_factor).
        use_cache: Reuse filtered spectra cached by an earlier run with the same settings.

    Returns:
        SpectraSet with the 2B data and the prepared, unfiltered and filtered spectra (reflectance).
    """
    data = load_2b(fits_path)
    prepared = prepare_spectra(data)
    unfiltered = filter_spectra(prepared, apply_filters=False, z_thresh=z_thresh, z_factor=z_factor)

    cache = _cache_path(fits_path, z_thresh, z_factor)
    filtered = _load_cache(cache, fits_path, prepared) if use_cache else None
    if filtered is None:
        filtered = filter_spectra(prepared, apply_filters=True, z_thresh=z_thresh, z_factor=z_factor)
        _save_cache(cache, fits_path, filtered)
        logger.info(f'Filtered spectra cached to {cache}')
    else:
        logger.info(f'Filtered spectra loaded from cache {cache}')

    return SpectraSet(data=data, prepared=prepared, unfiltered=unfiltered, filtered=filtered)


def pixel_image(values: np.ndarray, coords: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Place one value per pixel into an image with NaN elsewhere.

    Args:
        values: Value of each pixel, shape (n_pixels,). Keeps its unit.
        coords: (y, x) pixel coordinates, shape (n_pixels, 2).
        shape: (height, width) of the image in pixels.

    Returns:
        Image of the given shape, NaN where no value is given.
    """
    image = np.full(shape, np.nan)
    image[coords[:, 0], coords[:, 1]] = values
    return image
