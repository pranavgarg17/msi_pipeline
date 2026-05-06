import os
import sys
from pathlib import Path
import logging
import pandas as pd

# Slideflow imports cuCIM/CuPy immediately, so backend must be
# set before importing slideflow.
os.environ["SF_SLIDE_BACKEND"] = "cucim"

import slideflow as sf

# --------- SETTINGS ---------

PROJECT_DIR = os.environ.get("PROJECT_DIR", "data")
SOURCE_ANNOTATIONS = os.environ.get("SOURCE_ANNOTATIONS", "data/tcga3_detailed.csv")
MATCHED_ANNOTATIONS = os.environ.get("MATCHED_ANNOTATIONS", "data/annotations.csv")
TFRECORDS_DIR = os.environ.get("TFRECORDS_DIR", "data/tfrecords")
SLIDE_DIR = os.environ.get("SLIDE_DIR", "gcs_mount/TCGA/TCGA_COAD/TCGA_COAD")

TILE_PX = int(os.environ.get("TILE_PX", "299"))
TILE_UM = os.environ.get("TILE_UM", "10x")
MAX_SLIDES = int(os.environ.get("MAX_SLIDES", "150"))
NUM_THREADS = int(os.environ.get("NUM_THREADS", "8"))
SOURCE_NAME = os.environ.get("SOURCE_NAME", "dataset")

# --------- LOGGING ---------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.FileHandler("tile_extraction.log"),
        logging.StreamHandler(sys.stdout),
    ],
    force=True,
)
logger = logging.getLogger("tiles")


def slide_priority(name: str) -> tuple[int, str]:
    """Prefer diagnostic tumor slides, then tissue slides, then anything else."""
    if "-01Z-" in name and "-DX" in name:
        return (0, name)
    if "-01A-" in name and "-TS" in name:
        return (1, name)
    if "-01A-" in name and "-BS" in name:
        return (2, name)
    if "-01" in name:
        return (3, name)
    return (9, name)


def load_slide_index(slide_dir: str) -> dict[str, str]:
    """Map TCGA sample IDs such as TCGA-AA-3531-01 to full slide stems."""
    index: dict[str, str] = {}
    for path in sorted(Path(slide_dir).glob("*.svs")):
        stem = path.stem
        sample_id = stem[:15]
        current = index.get(sample_id)
        if current is None or slide_priority(stem) < slide_priority(current):
            index[sample_id] = stem
    return index


def matched_annotations(source_csv: str, slide_dir: str, limit: int) -> pd.DataFrame:
    df = pd.read_csv(source_csv, dtype=str)
    if "sample_id" not in df.columns:
        raise ValueError(f"{source_csv} must contain a 'sample_id' column")

    if limit > 0:
        df = df.head(limit).copy()
    else:
        df = df.copy()

    slide_index = load_slide_index(slide_dir)
    df["slide"] = df["sample_id"].map(slide_index)
    missing = df["slide"].isna()
    if missing.any():
        missing_ids = ", ".join(df.loc[missing, "sample_id"].head(10))
        logger.warning(
            "Dropping %d annotations without a matching .svs file. First missing: %s",
            int(missing.sum()),
            missing_ids,
        )
        df = df.loc[~missing].copy()

    return df


def main():
    Path(PROJECT_DIR).mkdir(exist_ok=True, parents=True)
    Path(TFRECORDS_DIR).mkdir(exist_ok=True, parents=True)

    if not Path(SLIDE_DIR).exists():
        logger.error(f"Slide directory {SLIDE_DIR} not found. Please ensure the bucket is mounted.")
        return

    logger.info(f"Slideflow backend: {sf.slide_backend()}")
    logger.info(f"Slide directory: {SLIDE_DIR}")
    logger.info(f"TFRecords output: {Path(TFRECORDS_DIR).resolve()}")
    logger.info(f"Tile size: {TILE_PX}px @ {TILE_UM}")

    df = matched_annotations(SOURCE_ANNOTATIONS, SLIDE_DIR, MAX_SLIDES)
    if df.empty:
        logger.error("No annotations matched available slides.")
        return

    Path(MATCHED_ANNOTATIONS).parent.mkdir(exist_ok=True, parents=True)
    df.to_csv(MATCHED_ANNOTATIONS, index=False)
    logger.info(f"Matched annotations written to {MATCHED_ANNOTATIONS}")
    logger.info(f"Matched slides: {len(df)}")
    logger.info(f"Sample matched slide: {df['slide'].iloc[0]}")

    dataset = sf.Dataset(
        slides=SLIDE_DIR,
        tfrecords=TFRECORDS_DIR,
        tile_px=TILE_PX,
        tile_um=TILE_UM,
        annotations=df,
    )

    slide_paths = dataset.slide_paths()
    logger.info(f"Slide paths identified for extraction: {len(slide_paths)}")

    if not slide_paths:
        logger.warning("No slide paths matched. Check that 'slide' values match .svs filenames.")
        return

    logger.info("Starting tile extraction...")
    dataset.extract_tiles(
        save_tiles=False,
        save_tfrecords=True,
        source=SOURCE_NAME,
        num_threads=NUM_THREADS,
        skip_extracted=True,
        qc=None,
        report=True
    )
    logger.info("Tile extraction process finished.")

if __name__ == "__main__":
    main()
