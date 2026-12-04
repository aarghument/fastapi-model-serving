from fastapi import FastAPI

from src.api.healthcheck import health_router
from src.api.predict import prediction_router
from src.core.error_handlers import register_error_handlers
from src.core.lifespan import lifespan

from src.api.dataset import dataset_router
from src.api.model import model_router

app = FastAPI(lifespan=lifespan)

register_error_handlers(app)

app.include_router(dataset_router)
app.include_router(model_router)
app.include_router(prediction_router)
app.include_router(health_router)


@app.get("/", tags=["Root"])
def root():
    return {"message": "ml churn service is running"}
