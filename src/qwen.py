import os
import socket
import subprocess
import time
from contextlib import contextmanager
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from src.validation import ROOT

MODEL_ID = "Qwen2.5-3B-Instruct-Q4_K_M"
VISION_MODEL_ID = "Qwen2.5-VL-3B-Instruct-Q4_K_M"
RUNTIME_VERSION = "b8648"
LOCAL_DIR = ROOT / "data/local/qwen"
WEIGHTS = LOCAL_DIR / "qwen2.5-3b-instruct-q4_k_m.gguf"
VISION_WEIGHTS = LOCAL_DIR / f"{VISION_MODEL_ID}.gguf"
VISION_PROJECTOR = LOCAL_DIR / "mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf"
SERVER = LOCAL_DIR / "runtime/llama-server.exe"
LOCAL_HTTP = build_opener(ProxyHandler({}))


@contextmanager
def local_server(*, context_tokens, log_path, vision=False, gpu_layers=0, server_path=None):
    server_path = SERVER if server_path is None else server_path
    if not server_path.is_file() or not WEIGHTS.is_file():
        raise ValueError("Local Qwen is not installed. Run: python scripts/setup_qwen.py")
    if vision and not (VISION_WEIGHTS.is_file() and VISION_PROJECTOR.is_file()):
        raise ValueError("Local Qwen-VL is not installed. Run: python scripts/setup_qwen.py --vision")
    weights = VISION_WEIGHTS if vision else WEIGHTS
    model = VISION_MODEL_ID if vision else MODEL_ID

    with socket.socket() as address:
        address.bind(("127.0.0.1", 0))
        port = address.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [
        str(server_path), "--model", str(weights), "--alias", model,
        "--host", "127.0.0.1", "--port", str(port), "--ctx-size", str(context_tokens),
        "--parallel", "1", "--n-gpu-layers", str(gpu_layers), "--no-context-shift",
    ]
    if vision:
        command.extend(["--mmproj", str(VISION_PROJECTOR), "--no-mmproj-offload"])
    with log_path.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            deadline = time.monotonic() + 90
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with LOCAL_HTTP.open(f"{url}/health", timeout=1):
                        break
                except (URLError, TimeoutError):
                    time.sleep(0.25)
            else:
                raise RuntimeError(f"{model} did not start. See {log_path}")
            yield f"{url}/v1"
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
