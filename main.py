import traceback

from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager

from models.feature_vector_churn import FeatureVectorChurn
from ready_model import load_model

from routers.dataset import router
from routers.model import model_router, model_state


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        model = load_model()
        model_state.update(model.metadata)

    except Exception:
        raise HTTPException(status_code=500, detail=traceback.format_exc())

    yield

app = FastAPI(lifespan=lifespan)
app.include_router(router)
app.include_router(model_router)

@app.get("/")
async def root():
    return {"message": "ml churn service is running"}


@app.post("/predict")
async def predict(row: FeatureVectorChurn):
    return row
