"""应用入口只负责装配配置、中间件和路由。"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import chat, health, knowledge
from app.core.config import Settings
from app.core.logging import configure_logging, log_request
from app.graph.workflow import build_workflow, workflow
from app.llm.client import open_model


def create_app() -> FastAPI:
    settings = Settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        async with open_model(settings) as model:
            application.state.graph = (
                build_workflow(model, rag_enabled=settings.rag_enabled) if model else workflow
            )
            yield

    application = FastAPI(title=settings.app_name, version="0.3.0", lifespan=lifespan)
    application.state.mode = settings.llm_mode
    if settings.llm_mode == "mock":
        application.state.graph = workflow
    application.middleware("http")(log_request)
    application.include_router(health.router)
    application.include_router(chat.router, prefix="/api/v1")
    application.include_router(knowledge.router, prefix="/api/v1")
    return application


app = create_app()
