from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from shared.config import settings


@asynccontextmanager
async def app_lifespan(_: FastAPI):
    settings.ensure_managed_directories()
    yield
