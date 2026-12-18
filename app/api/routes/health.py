"""从当前应用读取服务名与版本，保持与 OpenAPI 一致。"""

from fastapi import APIRouter, Request

from app.schemas.health import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health")
async def health(request: Request) -> HealthResponse:
    return HealthResponse(status="ok", service=request.app.title, version=request.app.version)
