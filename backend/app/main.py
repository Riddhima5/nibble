"""Nibble API: food segmentation and calorie estimation."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import foods, health, history, models, predict
from app.core.config import get_settings
from app.ml.registry import ModelRegistry
from app.nutrition.calories import get_food_db

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    get_food_db()  # fail fast if the nutrition table is broken
    app.state.registry = ModelRegistry(settings)  # models are loaded exactly once, here
    history.init_history(app)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Nibble API",
        description="Know what you eat: food segmentation and calorie estimation.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    for module in (health, models, predict, history, foods):
        app.include_router(module.router, prefix="/api")
    return app


app = create_app()
