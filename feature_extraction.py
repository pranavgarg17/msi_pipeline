# extract_features.py

import os
from pathlib import Path

os.environ.setdefault("SF_SLIDE_BACKEND", "cucim")
if "CONDA_PREFIX" not in os.environ:
    default_conda = Path("/opt/miniforge3/envs/pathology310")
    if default_conda.exists():
        os.environ["CONDA_PREFIX"] = str(default_conda)

import json
import logging
import slideflow as sf

PROJECT_DIR   = "data"
BAGS_DIR      = "data/bags"
ANNOTATIONS   = "data/annotations.csv"

CHUNK_SIZE    = 50
PROGRESS_FILE = "feature_progress.json"

TILE_PX = int(os.environ.get("TILE_PX", "299"))
TILE_UM = os.environ.get("TILE_UM", "10x")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("features")

def load_progress():
    if Path(PROGRESS_FILE).exists():
        return json.load(open(PROGRESS_FILE))
    return {"done": []}

def save_progress(p):
    json.dump(p, open(PROGRESS_FILE, "w"), indent=2)

def main():

    TFRECORDS_DIR = "data/tfrecords"

    project = sf.load_project(PROJECT_DIR)

    dataset = sf.Dataset(
        tfrecords=TFRECORDS_DIR,
        annotations=ANNOTATIONS,
        tile_px=TILE_PX,
        tile_um=TILE_UM
    )

    logger.info(f"Dataset slides: {len(dataset.slides())}")  # MUST BE 595

    slides = dataset.slides()

    chunks = [slides[i:i+CHUNK_SIZE] for i in range(0, len(slides), CHUNK_SIZE)]

    extractor = sf.build_feature_extractor('ctranspath', resize=True)

    progress = load_progress()

    for i, chunk in enumerate(chunks):

        if i in progress["done"]:
            continue

        logger.info(f"Chunk {i+1}/{len(chunks)}")

        ds = dataset.filter(filters={'slide': chunk})

        project.generate_feature_bags(
            extractor,
            ds,
            outdir=BAGS_DIR
        )

        progress["done"].append(i)
        save_progress(progress)

    logger.info("Feature extraction complete")


if __name__ == "__main__":
    main()
