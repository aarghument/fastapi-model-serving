from pathlib import Path
from fastapi import Request, APIRouter

from src.schemas.healtcheck import HealthResponse

health_router = APIRouter()


@health_router.get("/health", response_model=HealthResponse, tags=["Health"])
def health(request: Request):
    model_loaded = getattr(request.app.state, "model", None) is not None

    data_dir = Path(__file__).resolve().parent.parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    data_path = data_dir / "churn_dataset.csv"

    return HealthResponse(
        status="healthy" if model_loaded and data_path.exists() else "unhealthy",
        model_loaded=model_loaded,
        dataset_available=data_path.exists(),
    )
