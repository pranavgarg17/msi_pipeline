# train_mil.py

import os
from pathlib import Path

os.environ.setdefault("SF_SLIDE_BACKEND", "cucim")
if "CONDA_PREFIX" not in os.environ:
    default_conda = Path("/opt/miniforge3/envs/pathology310")
    if default_conda.exists():
        os.environ["CONDA_PREFIX"] = str(default_conda)

import slideflow as sf
import slideflow.mil as mil
import logging

PROJECT_DIR = "data"
BAGS_DIR    = "data/bags"
MODELS_DIR  = "data/models"
ANNOTATIONS = "data/annotations.csv"

TILE_PX = int(os.environ.get("TILE_PX", "299"))
TILE_UM = os.environ.get("TILE_UM", "10x")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mil")

def main():

    TFRECORDS_DIR = "data/tfrecords"

    project = sf.load_project(PROJECT_DIR)

    dataset = sf.Dataset(
        tfrecords=TFRECORDS_DIR,
        annotations=ANNOTATIONS,
        tile_px=TILE_PX,
        tile_um=TILE_UM
    )

    logger.info(f"Dataset slides: {len(dataset.slides())}")  

    train_ds, test_ds = dataset.split(
        labels='msi_status_final',
        val_fraction=0.3
    )

    config = mil.mil_config(
        model='transmil',
        epochs=20,
        batch_size=4,
        bag_size=512
    )

    project.train_mil(
        config=config,
        outcomes='msi_status_final',
        train_dataset=train_ds,
        val_dataset=test_ds,
        bags=BAGS_DIR,
        outdir=MODELS_DIR
    )

    # project.train_mil returns the Learner object, but evaluate_mil needs the path.
    # We find the latest model directory created in MODELS_DIR.
    import glob
    model_dirs = [d for d in glob.glob(os.path.join(MODELS_DIR, '*')) if os.path.isdir(d)]
    latest_model = max(model_dirs, key=os.path.getmtime)

    logger.info(f"Training complete. Model saved to {latest_model}")

    logger.info("Evaluating on test set...")
    # Capture the predictions dataframe
    predictions_df = project.evaluate_mil(
        model=latest_model,
        dataset=test_ds,
        outcomes='msi_status_final',
        bags=BAGS_DIR,
        outdir=MODELS_DIR
    )

    # Calculate and store numerical metrics
    import json
    from slideflow.stats import metrics as sf_metrics
    from slideflow.mil import utils as mil_utils

    # Rename columns to include the outcome name, which is required by classification_metrics
    predictions_df = mil_utils.rename_df_cols(predictions_df, 'msi_status_final', categorical=True)

    # This calculates AUC, AP, etc. and saves plots to the model directory
    results = sf_metrics.classification_metrics(predictions_df, data_dir=latest_model)
    
    # Save the numerical results to a JSON file in the model directory
    metrics_path = os.path.join(latest_model, 'test_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(results, f, indent=4)

    logger.info(f"Evaluation complete. Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
