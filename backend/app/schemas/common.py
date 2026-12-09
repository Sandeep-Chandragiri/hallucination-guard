"""Common response schemas used across core endpoints."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RootResponse(BaseModel):
    """Response model for the root service discovery endpoint."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., description="Application name.")
    version: str = Field(..., description="Application semantic version.")
    description: str = Field(..., description="Short platform description.")
    status: Literal["running"] = Field(
        default="running",
        description="Current runtime status of the API.",
    )
    docs_url: str = Field(..., description="Interactive Swagger UI path.")
    health_url: str = Field(..., description="Health check endpoint path.")


class HealthResponse(BaseModel):
    """Response model for the API health check endpoint."""

    model_config = ConfigDict(frozen=True)

    status: Literal["healthy"] = Field(
        default="healthy",
        description="Service health indicator.",
    )
    service: str = Field(..., description="Service name.")
    version: str = Field(..., description="Service version.")
    environment: str = Field(..., description="Active deployment environment.")
    timestamp: datetime = Field(..., description="UTC timestamp of the health check.")
