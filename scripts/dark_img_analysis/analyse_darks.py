"""
Dark image analysis on Level 1A FITS files, kept separate from the pipeline.

Usage:
    uv run scripts/dark_img_analysis/analyse_darks.py load outputs/darks/darks_2026/111/asp_1A_sc_vis_111__1_1.fits
"""
import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits

from aspect_pipeline.levels.level_1.extract_cds import extract_cds
from aspect_pipeline.utils.loggin_config import setup_logging

logger = logging.getLogger(__name__)

IMAGING_CHANNELS = ("Vis", "NIR1", "NIR2")
NIR_CHANNELS = ("NIR1", "NIR2")
NIR_RAW_SHAPE = (518, 648)  # (rows, columns) including CDS pixels
NIR_CLEAN_SHAPE = (512, 640)  # (rows, columns) after CDS extraction


@dataclass(frozen=True)
class DarkCube:
    """
    Frames and per-frame metadata of one Level 1A FITS file.

    Attributes:
        path: Path to the FITS file.
        channel: Channel name, one of 'Vis', 'NIR1', 'NIR2'.
        frame_ids: Frame ids in data order, e.g. ['000', '001', ...].
        data: Frame data [DN], shape (frames, rows, columns), float64. For NIR
            channels the CDS pixels are removed, leaving 512 x 640 frames.
        wavelengths: Wavelength of each frame [nm], shape (frames,).
        exposures: Exposure time of each frame [s], shape (frames,).
    """
    path: Path
    channel: str
    frame_ids: list[str]
    data: np.ndarray
    wavelengths: np.ndarray
    exposures: np.ndarray


def _header_float(header: fits.Header, key: str) -> float:
    """
    Read a header value as a float.

    Args:
        header: FITS header.
        key: Header keyword.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the key is missing or the value is not numeric.
    """
    value = header.get(key)
    if value is None:
        raise ValueError(f"Missing header key: {key}")
    try:
        return float(value)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Header key {key} is not numeric: {value!r}") from e


def remove_cds(data: np.ndarray, name: str) -> np.ndarray:
    """
    Remove the CDS pixels from each NIR frame using the pipeline's extract_cds.

    Args:
        data: NIR frame data [DN], shape (frames, 518, 648) or already (frames, 512, 640).
        name: File name used in error messages.

    Returns:
        Frame data [DN] of shape (frames, 512, 640).

    Raises:
        ValueError: If the frames are neither 518 x 648 nor 512 x 640.
    """
    frame_shape = data.shape[1:]
    if frame_shape == NIR_CLEAN_SHAPE:
        return data
    if frame_shape != NIR_RAW_SHAPE:
        raise ValueError(
            f"{name}: unexpected NIR frame shape {frame_shape}, expected {NIR_RAW_SHAPE} or {NIR_CLEAN_SHAPE}"
        )
    return np.stack([extract_cds(frame)[0] for frame in data])


def load_dark_fits(path: Path) -> DarkCube:
    """
    Load the frames, wavelengths and exposure times from a Level 1A FITS file.

    Args:
        path: Path to a Level 1A FITS file of an imaging channel.

    Returns:
        DarkCube with data [DN] as float64 of shape (frames, rows, columns),
        wavelengths [nm] and exposures [s] as float64 arrays of shape (frames,),
        all in the order of the {channel}_FRAMES header entry. NIR frames have
        their CDS pixels removed (512 x 640).

    Raises:
        ValueError: If the channel is not Vis, NIR1 or NIR2, a required header
            key is missing or not numeric, the number of frames in the data
            does not match {channel}_FRAMES, or a NIR frame has an unexpected shape.
    """
    path = Path(path)
    with fits.open(path) as hdul:
        header = hdul[0].header
        raw = hdul[0].data
        data = None if raw is None else np.asarray(raw, dtype=np.float64)

    channel = header.get("CHANNELS")
    if channel not in IMAGING_CHANNELS:
        raise ValueError(f"Unsupported channel {channel!r} in {path.name}. Expected one of {IMAGING_CHANNELS}.")

    frames_value = header.get(f"{channel}_FRAMES")
    if frames_value is None:
        raise ValueError(f"Missing header key: {channel}_FRAMES")
    frame_ids = [f.strip() for f in str(frames_value).split(",") if f.strip()]

    if data is None or data.ndim != 3:
        shape = None if data is None else data.shape
        raise ValueError(f"Expected a 3D data cube (frames, rows, columns) in {path.name}, got shape {shape}")
    if data.shape[0] != len(frame_ids):
        raise ValueError(
            f"{path.name}: data has {data.shape[0]} frames but {channel}_FRAMES lists {len(frame_ids)}"
        )

    if channel in NIR_CHANNELS:
        data = remove_cds(data, path.name)

    task_number = header.get(f"{channel}_TASK_NUMBER")
    if task_number is not None and str(task_number).strip() != str(len(frame_ids)):
        logger.warning(
            f"{path.name}: {channel}_TASK_NUMBER = {task_number} but {channel}_FRAMES lists "
            f"{len(frame_ids)} frames. Using {channel}_FRAMES."
        )

    wavelengths = np.array([_header_float(header, f"{channel}_WL_{fid}") for fid in frame_ids], dtype=np.float64)
    exposures = np.array([_header_float(header, f"{channel}_EXP_{fid}") for fid in frame_ids], dtype=np.float64)

    return DarkCube(
        path=path,
        channel=channel,
        frame_ids=frame_ids,
        data=data,
        wavelengths=wavelengths,
        exposures=exposures,
    )


def print_summary(cube: DarkCube) -> None:
    """Print the channel, data shape and a per-frame table of id, wavelength, exposure, mean and std."""
    print(f"File:     {cube.path}")
    print(f"Channel:  {cube.channel}")
    print(f"Shape:    {cube.data.shape} (frames, rows, columns)")
    print()
    print(f"{'Frame':>5}  {'WL [nm]':>8}  {'Exp [s]':>12}  {'Mean [DN]':>10}  {'Std [DN]':>9}")
    for i, fid in enumerate(cube.frame_ids):
        frame = cube.data[i]
        print(
            f"{fid:>5}  {cube.wavelengths[i]:>8.1f}  {cube.exposures[i]:>12.6g}  "
            f"{frame.mean():>10.2f}  {frame.std():>9.2f}"
        )


def main() -> None:
    """Command line interface for the dark image analysis script."""
    parser = argparse.ArgumentParser(prog="analyse_darks")
    sub = parser.add_subparsers(dest="cmd", required=True)

    load = sub.add_parser("load", help="Load a Level 1A FITS file and print a per-frame summary")
    load.add_argument("fits_file", help="Path to a Level 1A FITS file (Vis, NIR1 or NIR2)")

    args = parser.parse_args()
    setup_logging("INFO")

    if args.cmd == "load":
        try:
            cube = load_dark_fits(Path(args.fits_file).expanduser())
        except (ValueError, OSError) as e:
            logger.error(str(e))
            sys.exit(1)
        print_summary(cube)


if __name__ == "__main__":
    main()
