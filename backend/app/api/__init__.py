"""API router aggregation."""

from fastapi import APIRouter

from app.api.routes import health_router

api_router = APIRouter()
api_router.include_router(health_router)

__all__ = ["api_router"]
