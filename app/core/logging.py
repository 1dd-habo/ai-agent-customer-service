"""统一应用与 Uvicorn 的控制台日志，避免重复输出访问记录。"""

import logging
from logging.config import dictConfig
from time import perf_counter
from uuid import uuid4

from fastapi import Request


def configure_logging(level: str) -> None:
    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {"default": {"format": "%(asctime)s %(levelname)s %(name)s %(message)s"}},
            "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "default"}},
            "loggers": {
                name: {"handlers": ["console"], "level": level, "propagate": False}
                for name in ("app", "uvicorn", "uvicorn.error")
            }
            | {"uvicorn.access": {"handlers": [], "propagate": False}},
        }
    )


async def log_request(request: Request, call_next):
    """只记录路由模板和耗时，排除查询参数、对话内容和客户标识。"""
    request_id = uuid4().hex
    started = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", "unmatched")
        logger = logging.getLogger("app.http")
        logger.log(
            logging.ERROR if status >= 500 else logging.INFO,
            "request_id=%s method=%s route=%s status=%d elapsed_ms=%.2f",
            request_id,
            request.method,
            route,
            status,
            (perf_counter() - started) * 1000,
        )
