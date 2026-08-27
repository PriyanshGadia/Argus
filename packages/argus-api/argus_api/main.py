"""Argus API — Main FastAPI application entry point."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from argus_core.config import settings
from fastapi import FastAPI


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan — setup and teardown."""
    # Startup
    print(f"🔭 Argus API starting on {settings.api_host}:{settings.api_port}")
    print(f"📊 Database: {settings.db_host}:{settings.db_port}/{settings.db_name}")
    yield
    # Shutdown
    print("🔭 Argus API shutting down")


app = FastAPI(
    title="Argus",
    description="Institutional-Grade Alpha + RegTech Platform",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check() -> dict[str, str]:
    """Basic health check endpoint."""
    return {"status": "healthy", "version": "0.1.0"}


@app.get("/")
async def root() -> dict[str, str]:
    """Root endpoint."""
    return {
        "name": "Argus",
        "description": "Institutional-Grade Alpha + RegTech Platform",
        "pillars": "Alpha (RSMG-Net) + Sentinel (AIF Compliance SaaS)",
    }


# Router imports will be added as services are built:
# from argus_api.routers import data, alpha, portfolio, sentinel, copilot
# app.include_router(data.router, prefix="/api/v1/data", tags=["data"])
# app.include_router(alpha.router, prefix="/api/v1/alpha", tags=["alpha"])
# app.include_router(portfolio.router, prefix="/api/v1/portfolio", tags=["portfolio"])
# app.include_router(sentinel.router, prefix="/api/v1/sentinel", tags=["sentinel"])
# app.include_router(copilot.router, prefix="/api/v1/copilot", tags=["copilot"])
