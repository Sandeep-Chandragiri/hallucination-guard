"""FastAPI application entrypoint for Hallucination Guard."""

from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware

from app.api import api_router
from app.api.routes import detection_router, llm_router
from app.core.config import get_settings
from app.schemas.common import RootResponse


def create_application() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()

    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=settings.APP_DESCRIPTION,
        debug=settings.DEBUG,
        docs_url=settings.DOCS_URL,
        redoc_url=settings.REDOC_URL,
        openapi_url=settings.OPENAPI_URL,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(api_router, prefix=settings.API_V1_PREFIX)
    application.include_router(llm_router, prefix=settings.API_V1_PREFIX)
    application.include_router(detection_router, prefix=settings.API_V1_PREFIX)

    @application.get(
        "/",
        response_model=RootResponse,
        status_code=status.HTTP_200_OK,
        tags=["Root"],
        summary="Service Information",
        description="Return basic metadata and navigation links for Hallucination Guard.",
    )
    async def root() -> RootResponse:
        """Return service metadata and key endpoint paths."""
        return RootResponse(
            name=settings.APP_NAME,
            version=settings.APP_VERSION,
            description=settings.APP_DESCRIPTION,
            status="running",
            docs_url=settings.DOCS_URL,
            health_url=f"{settings.API_V1_PREFIX}/health",
        )

    return application


app = create_application()
