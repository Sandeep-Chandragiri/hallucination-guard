"""Route modules for the v1 API."""

from app.api.routes.detection import router as detection_router
from app.api.routes.health import router as health_router
from app.api.routes.llm import router as llm_router

__all__ = ["detection_router", "health_router", "llm_router"]
