"""启动脚本用：等本地服务的模型加载并预热完成。

退出码：0 = 就绪，1 = 模型加载或预热失败，2 = 等待超时，3 = 服务一直没有起来（多半是端口被占用或 Python 出错）。

    python tools/wait_ready.py http://127.0.0.1:8765/api/health 120
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request

STARTUP_GRACE_SECONDS = 20.0  # 服务在这段时间里一次都没响应，就认为它没起来


def main() -> int:
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765/api/health"
    timeout = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0
    started = time.time()
    deadline = started + timeout
    last_error: object = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                health = json.loads(response.read().decode("utf-8"))
        except Exception as exc:  # 还没开始监听，或者请求被打断
            last_error = exc
            if time.time() - started > STARTUP_GRACE_SECONDS:
                print(f"FAILED: the service never answered at {url} ({last_error!r})")
                return 3
            time.sleep(0.5)
            continue
        if health.get("error"):
            print(f"MODEL ERROR: {health['error']}")
            return 1
        if health.get("ready"):
            timings = health.get("timings", {})
            print(f"READY: model={timings.get('model')} device={timings.get('device')} "
                  f"load={timings.get('model_load_ms')}ms first_inference={timings.get('first_inference_ms')}ms "
                  f"warmup={timings.get('warmup_ms')}ms steady={timings.get('steady_inference_ms')}ms")
            return 0
        time.sleep(0.5)
    print(f"TIMEOUT: the model was not ready within {timeout:.0f} s (last error: {last_error!r})")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
