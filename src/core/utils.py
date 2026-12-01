import json
import pickle
import uuid
from datetime import datetime
from pathlib import Path

from sklearn.pipeline import Pipeline

from src.core.logger import logger

model_state = {
    "trained": False,
    "trained_at": None,
    "model_id": None,
    "model_type": None,
    "hyperparameters": None,
    "metrics": None,
}


def generate_model_uid():
    return str(uuid.uuid4())


def save_model(pipeline: Pipeline, metrics: dict) -> None:
    checkpoint_dir = Path(__file__).resolve().parents[2] / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model_uid = generate_model_uid()
    path = checkpoint_dir / f"model_{model_uid}.pickle"

    classifier = pipeline.named_steps["classifier"]

    pipeline.metadata = {
        "trained": True,
        "model_id": model_uid,
        "trained_at": datetime.now(),
        "model_type": type(classifier).__name__,
        "hyperparameters": classifier.get_params(),
        "metrics": metrics,
    }

    with path.open("wb") as f:
        pickle.dump(pipeline, f, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info("Model checkpoint saved: %s", path)

    model_state.update(pipeline.metadata)


def load_model():
    checkpoint_dir = Path(__file__).resolve().parents[2] / "checkpoints"
    files = list(checkpoint_dir.glob("model_*.pickle"))

    if not files:
        logger.warning("No model checkpoints found: %s", checkpoint_dir)
        return None

    latest_file = max(files, key=lambda file: file.stat().st_mtime)

    with latest_file.open("rb") as f:
        model = pickle.load(f)

    model_state.update(model.metadata)

    logger.info("Model loaded: %s", latest_file)

    return model


def save_history(model_type, hyperparameters, metrics):
    checkpoint_dir = Path(__file__).resolve().parents[2] / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    path = checkpoint_dir / "training_history.json"

    training_history = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_type": model_type,
        "hyperparameters": hyperparameters,
        "metrics": metrics,
    }

    history = []

    if path.exists():
        content = path.read_text(encoding="utf-8").strip()

        if content:
            history = json.loads(content)

    history.append(training_history)

    with path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)
