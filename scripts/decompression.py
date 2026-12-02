"""
Standalone JPEG2000 decompression of acquisition folders, kept separate from the pipeline.

Usage:
    uv run scripts/decompression.py decompress data/darks_2026/acqseq_111/acq_000
"""
import argparse
import logging
import subprocess
import sys
from pathlib import Path

from aspect_pipeline.utils.loggin_config import setup_logging
from aspect_pipeline.utils.utilities import decompress_jp2

logger = logging.getLogger(__name__)


def decompress_folder(acq_dir: Path) -> tuple[list[Path], list[Path]]:
    """
    Decompress every .jp2 file in an acquisition folder into a sibling 'decompressed' folder.

    For example data/darks_2026/acqseq_111/acq_000/ is written to
    data/darks_2026/acqseq_111/decompressed/. Only files directly in acq_dir are
    read; subfolders are not searched. Existing outputs with the same name are
    overwritten. A file that fails to decompress is logged and skipped.

    Args:
        acq_dir: Folder containing the .jp2 files.

    Returns:
        A tuple (decompressed, failed): paths of the written output files, and
        paths of the input files that failed to decompress.

    Raises:
        ValueError: If acq_dir is not a directory or contains no .jp2 files.
    """
    acq_dir = Path(acq_dir)
    if not acq_dir.is_dir():
        raise ValueError(f"Not a directory: {acq_dir}")

    jp2_files = sorted(p for p in acq_dir.iterdir() if p.is_file() and p.suffix == ".jp2")
    if not jp2_files:
        raise ValueError(f"No .jp2 files found in {acq_dir}")

    output_dir = acq_dir.parent / "decompressed"
    logger.info(f"Decompressing {len(jp2_files)} files from {acq_dir} to {output_dir}")

    decompressed: list[Path] = []
    failed: list[Path] = []
    for jp2_file in jp2_files:
        try:
            decompressed.append(decompress_jp2(jp2_file, output_dir))
        except (subprocess.CalledProcessError, OSError) as e:
            logger.error(f"Failed to decompress {jp2_file.name}: {e}. Skipping the file.")
            failed.append(jp2_file)

    return decompressed, failed


def main() -> None:
    """Command line interface for the decompression script."""
    parser = argparse.ArgumentParser(prog="decompression")
    sub = parser.add_subparsers(dest="cmd", required=True)

    decompress = sub.add_parser("decompress", help="Decompress all .jp2 files in an acquisition folder")
    decompress.add_argument(
        "acq_dir",
        help="Acquisition folder with .jp2 files, e.g. data/darks_2026/acqseq_111/acq_000",
    )

    args = parser.parse_args()
    setup_logging("INFO")

    if args.cmd == "decompress":
        try:
            decompressed, failed = decompress_folder(Path(args.acq_dir).expanduser())
        except ValueError as e:
            logger.error(str(e))
            sys.exit(1)
        logger.info(f"Decompressed {len(decompressed)} files, {len(failed)} failed")
        if failed:
            sys.exit(1)


if __name__ == "__main__":
    main()
