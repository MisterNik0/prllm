"""Install the pinned local Qwen models and Windows x64 CPU runtime in the project."""
import argparse
import hashlib
import platform
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.qwen import LOCAL_DIR, RUNTIME_VERSION, SERVER, VISION_PROJECTOR, VISION_WEIGHTS, WEIGHTS

REVISION = "af75b7aaf5bb163ce4c5dab4e6b84d844e96265d"
WEIGHTS_URL = f"https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/{REVISION}/{WEIGHTS.name}?download=true"
WEIGHTS_SHA256 = "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
RUNTIME_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{RUNTIME_VERSION}/"
    f"llama-{RUNTIME_VERSION}-bin-win-cpu-x64.zip"
)
RUNTIME_SHA256 = "e20730aef693d6f5983163ccadc02c6723ee72d977e3e813cb133ce9c63ce740"
VISION_REVISION = "5037fcf163dd95d1e41d1974465f0898ed108ca2"
VISION_URL = f"https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/{VISION_REVISION}"
VISION_FILES = {
    VISION_WEIGHTS: "d02fe9b69ad8cadbbd228e387667af66612c44bed29ffc8eb1e7caf9ac486c12",
    VISION_PROJECTOR: "b9160fe9d814d1fadf68395677468534778b39ac33c2e7561b7b218626e60d5e",
}


def has_hash(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == expected


def download(url, path, expected, existing=None):
    if has_hash(path, expected):
        return
    if existing is not None and has_hash(existing, expected):
        existing.replace(path)
        return
    print(f"Downloading {path.name}…", flush=True)
    with tempfile.TemporaryDirectory(dir=LOCAL_DIR) as temporary:
        partial = Path(temporary) / path.name
        urlretrieve(url, partial)
        if not has_hash(partial, expected):
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision", action="store_true", help="Also install Qwen-VL and its projector")
    args = parser.parse_args()
    if platform.system() != "Windows" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise ValueError("This installer supports Windows x64. See README for other platforms.")
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    archive = LOCAL_DIR / "llama-cpp.zip"
    if not SERVER.is_file():
        download(RUNTIME_URL, archive, RUNTIME_SHA256)
        with tempfile.TemporaryDirectory(dir=LOCAL_DIR) as temporary:
            with ZipFile(archive) as source:
                source.extractall(temporary)
            servers = list(Path(temporary).rglob(SERVER.name))
            if len(servers) != 1:
                raise ValueError("Unexpected layout of the llama.cpp archive")
            shutil.copytree(servers[0].parent, SERVER.parent, dirs_exist_ok=True)
    download(WEIGHTS_URL, WEIGHTS, WEIGHTS_SHA256, LOCAL_DIR / "model.download")
    print(f"Qwen is ready: {WEIGHTS}")
    if args.vision:
        for path, digest in VISION_FILES.items():
            download(f"{VISION_URL}/{path.name}?download=true", path, digest, path.with_suffix(".download"))
        print(f"Qwen-VL is ready: {VISION_WEIGHTS}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
