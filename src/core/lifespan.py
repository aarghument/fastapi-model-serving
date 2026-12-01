from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.core.utils import load_model, model_state


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    try:
        model = load_model()
        if model is not None:
            app.state.model = model
        model_state.update(model.metadata)

    except Exception:
        app.state.model = None

    yield
