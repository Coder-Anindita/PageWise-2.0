"""
health.py — GET /health: a quick "is the server up?" check.

    GET /health  ->  {"status": "ok"}

Usage (in main.py):
    from app.api.routes import health
    app.include_router(health.router)
"""

from fastapi import APIRouter

# APIRouter = a small group of endpoints. main.py adds each group to the app.
# (Like express.Router() in MERN.)
router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> dict:
    return {"status": "ok"}
