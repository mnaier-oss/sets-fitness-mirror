"""FastAPI 本地服务：同时提供网页、健康检查和 WebSocket。

- 模型在服务启动时加载并预热（后台线程），预热成功才报告 READY；失败会带着原因报告 ERROR
- 同一时刻只允许一个健身镜会话：第二个连接会收到明确的错误，不会出现模型并发调用或计数互相覆盖
- 只监听 127.0.0.1，摄像头画面不离开这台机器，后端也不保存任何图像

运行（在 backend 目录下）：
    python main.py                 # 然后用浏览器打开 http://127.0.0.1:8765/
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import threading
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from config import PROJECT_DIR, load_config
from exercise_manager import RECOGNIZERS
from frame_protocol import MAX_FRAME_BYTES, PROTOCOL_VERSION
from model_service import PoseModelService
from ws_session import MirrorSession

log = logging.getLogger("mirror.server")

FRONTEND_FILES = ("index.html", "mirror.css", "mirror.js", "stickers.js", "manifest.json")  # 只托管这些，backend 目录不对外


class SessionRegistry:
    """只允许一个活动会话。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: MirrorSession | None = None

    @property
    def active(self) -> MirrorSession | None:
        with self._lock:
            return self._active

    def try_open(self, session: MirrorSession) -> bool:
        with self._lock:
            if self._active is not None and not self._active.closed:
                return False
            self._active = session
            return True

    def release(self, session: MirrorSession) -> None:
        with self._lock:
            if self._active is session:
                self._active = None


def create_app(config=None, model: PoseModelService | None = None) -> FastAPI:
    config = config or load_config()
    model = model if model is not None else PoseModelService(config)
    registry = SessionRegistry()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        model.start()  # 后台加载并预热，不阻塞服务启动；没就绪之前健康检查会如实报告
        yield
        model.release()

    app = FastAPI(version="V2.5", title="AI Fitness Mirror", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.model = model
    app.state.registry = registry
    app.state.config = config
    # 直接双击 index.html（file://）打开时，页面的来源是「null」，浏览器要服务端明确允许，页面才读得到健康检查的结果，
    # 否则会一直以为服务没启动。WebSocket 本来就不受同源策略限制；这里放开的只有只读的 HTTP 接口（健康检查、网页文件）
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "HEAD"], allow_headers=["*"])

    @app.get("/api/health")
    async def health() -> JSONResponse:
        """后端和模型的真实状态。ready 为 true 才表示可以开始用。"""
        snapshot = model.snapshot()
        active = registry.active
        snapshot.update({
            "status": "error" if snapshot["error"] else "ok" if snapshot["ready"] else "loading",
            "protocol_version": PROTOCOL_VERSION,
            "exercises": sorted(RECOGNIZERS),
            "active_session": active.snapshot() if active is not None else None,
        })
        return JSONResponse(snapshot)

    def send_frontend(name: str):
        path = PROJECT_DIR / name
        if not path.is_file():
            return JSONResponse({"error": f"{name} not found"}, status_code=404)
        return FileResponse(path, headers={"Cache-Control": "no-cache"})  # 改了网页刷新就是最新的

    app.add_api_route("/", lambda: send_frontend("index.html"), include_in_schema=False)
    for name in FRONTEND_FILES:
        app.add_api_route(f"/{name}", (lambda n=name: send_frontend(n)), include_in_schema=False)
    if (PROJECT_DIR / "icons").is_dir():
        app.mount("/icons", StaticFiles(directory=PROJECT_DIR / "icons"), name="icons")

    @app.websocket("/ws")
    async def mirror_ws(websocket: WebSocket) -> None:
        await websocket.accept()  # 先接受，这样拒绝的理由也能送到对方
        if not model.ready:
            reason = model.snapshot()
            await websocket.send_text(json.dumps({
                "type": "error", "code": "model_not_ready", "fatal": True,
                "message": "本地 AI 模型还没有准备好，请稍等几秒再打开健身镜",
                "model_state": reason["state"], "detail": reason["error"],
            }, ensure_ascii=False))
            await websocket.close(code=1013)
            return
        loop = asyncio.get_running_loop()
        session = MirrorSession(model, config, loop)
        if not registry.try_open(session):
            await websocket.send_text(json.dumps({
                "type": "error", "code": "session_exists", "fatal": True,
                "message": "健身镜已经在另一个页面打开了，请先关闭那边的健身镜",
            }, ensure_ascii=False))
            await websocket.close(code=1013)
            return

        session.start()
        sender = asyncio.create_task(session.sender(websocket.send_text))
        metrics_task = asyncio.create_task(session.metrics_loop())
        try:
            session.announce()
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                data = message.get("bytes")
                if data is not None:
                    session.submit_frame(data)
                elif message.get("text") is not None:
                    session.submit_command(message["text"])
                if session.close_requested:
                    # 让有序队列里的确认和事件先发完再关
                    await asyncio.sleep(0.05)
                    break
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            sender.cancel()
            metrics_task.cancel()
            session.mark_closed()
            registry.release(session)
            with suppress(Exception):
                await websocket.close()
            session.join(timeout=2.0)

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="AI 健身镜本地服务")
    parser.add_argument("--host", help="默认取配置里的 127.0.0.1")
    parser.add_argument("--port", type=int, help="默认取配置里的端口")
    parser.add_argument("--log-level", default="info")
    parser.add_argument("--gpu",action="store_true",help="CUDA device 0 with FP16")
    parser.add_argument("--weights",type=Path,help="Trusted local pose model")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    config = load_config()
    if args.gpu or args.weights:
        from motion_lab import lab_config
        config = lab_config(args.weights,args.gpu)
    app = create_app(config)
    log.info("serving on http://%s:%s/  (model: %s, %s)", config.server_host, args.port or config.server_port,
             config.pose.model_path,config.pose.device)
    uvicorn.run(app, host=args.host or config.server_host, port=args.port or config.server_port,
                log_level=args.log_level, access_log=False, ws_max_size=MAX_FRAME_BYTES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
