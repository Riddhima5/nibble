"""The food table, so the UI can recompute a portion when the user corrects a label."""

from fastapi import APIRouter

from app.nutrition.calories import get_food_db
from app.schemas import FoodInfo

router = APIRouter(tags=["foods"])


@router.get("/foods", response_model=list[FoodInfo])
def list_foods() -> list[FoodInfo]:
    db = get_food_db()
    return [
        FoodInfo(
            class_id=c.id,
            name=c.name,
            category=c.category,
            kcal_per_100g=c.kcal_per_100g,
            avg_thickness_cm=c.avg_thickness_cm,
            density_g_per_cm3=c.density_g_per_cm3,
            serving_g=c.serving_g,
            max_grams=c.max_grams,
        )
        for c in sorted(db.classes.values(), key=lambda c: c.name.lower())
        if c.id != 0
    ]
