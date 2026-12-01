from fastapi import FastAPI

from models.feature_vector_churn import FeatureVectorChurn

from routers.dataset import router
from routers.model import model_router
app = FastAPI()
app.include_router(router)
app.include_router(model_router)

@app.get("/")
async def root():
    return {"message": "ml churn service is running"}


@app.post("/predict")
async def predict(row: FeatureVectorChurn):
    return row

for route in router.routes:
    print(route.path)

print("OpenAPI paths:")
print(list(app.openapi()["paths"]))