from fastapi import FastAPI

from ..core.logging import setup_logging
from .routes import tasks as tasks_routes

setup_logging()

app = FastAPI(title="NaviLake API", version="0.1.0")
app.include_router(tasks_routes.router)
