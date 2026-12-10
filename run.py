import argparse
import hashlib
import os
import sys
from contextlib import ExitStack, nullcontext
from datetime import datetime, timezone
from pathlib import Path

from src import agent, baseline
from src.llm import LLM
from src.paper_loader import paper_for
from src.qwen import MODEL_ID, RUNTIME_VERSION, local_server
from src.validation import ROOT, index_unique, json_line, read_jsonl
from src.vision import VisionReader


def main():
    parser = argparse.ArgumentParser(description="Verify scientific claims against article blocks")
    parser.add_argument("--method", choices=("baseline", "agent"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provider", choices=("qwen-local", "openai-compatible"), default="qwen-local")
    parser.add_argument("--model", help="Model ID for an OpenAI-compatible endpoint")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context-tokens", type=int, default=24576)
    parser.add_argument("--context-chars", type=int, default=48000)
    parser.add_argument("--gpu-layers", type=int, default=0, help="Local model layers to offload")
    parser.add_argument("--llama-server", type=Path, help="Optional same-version local runtime binary")
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--no-self-check", action="store_true")
    parser.add_argument("--no-vision", action="store_true", help="Run the agent without PDF image reading")
    args = parser.parse_args()
    if min(args.context_tokens, args.context_chars, args.top_k) <= 0 or not 0 <= args.temperature <= 2:
        parser.error("Use positive context limits/top-k and a temperature in [0, 2]")
    if args.method == "baseline" and (args.no_self_check or args.no_vision):
        parser.error("--no-self-check and --no-vision are agent ablations")
    is_local = args.provider == "qwen-local"
    if args.gpu_layers < 0 or (not is_local and (args.gpu_layers or args.llama_server)):
        parser.error("GPU offload and runtime binary apply to the local provider only")
    if is_local:
        if args.model not in (None, MODEL_ID):
            parser.error(f"The bundled local model is {MODEL_ID}")
        args.model = MODEL_ID
    else:
        args.model = args.model or os.getenv("SCIAUDIT_MODEL")
        if not args.model or not os.getenv("SCIAUDIT_BASE_URL"):
            parser.error("Set SCIAUDIT_BASE_URL and select a model for the compatible endpoint")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    rows = read_jsonl(args.input, "input")
    index_unique(rows)
    if not rows:
        parser.error("Input contains no claims")
    papers = {row["article_path"]: paper_for(row) for row in rows}
    fingerprints = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in papers
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log_path = log_dir / f"{args.method}-{stamp}.jsonl"
    server = (
        local_server(context_tokens=args.context_tokens, log_path=log_path.with_suffix(".server.log"),
                     gpu_layers=args.gpu_layers, server_path=args.llama_server)
        if is_local else nullcontext(os.environ["SCIAUDIT_BASE_URL"])
    )
    with server as base_url, ExitStack() as resources:
        llm = LLM(model=args.model, provider=args.provider, temperature=args.temperature,
                  seed=args.seed, base_url=base_url,
                  api_key=None if is_local else os.getenv("SCIAUDIT_API_KEY"))
        vision = None
        if args.method == "agent" and not args.no_vision:
            vision = VisionReader(resources, log_path.with_suffix(".vision.server.log"), args.seed)
        return run_batch(args, rows, papers, fingerprints, log_path, llm, vision)


def run_batch(args, rows, papers, fingerprints, log_path, llm, vision):
    settings = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    code = [ROOT / "run.py", *sorted((ROOT / "src").glob("*.py"))]
    failures = 0
    with args.output.open("x", encoding="utf-8") as output, log_path.open("x", encoding="utf-8") as log:
        log.write(json_line({
            "settings": settings, "article_sha256": fingerprints,
            "local_runtime": RUNTIME_VERSION if llm.provider == "qwen-local" else None,
            "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
            "code_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in code},
        }))
        for row in rows:
            trace = {"instance_id": row["instance_id"]}
            llm.calls.clear()
            try:
                options = (llm, row, papers[row["article_path"]], args.context_chars, trace)
                if args.method == "agent":
                    result = agent.predict(*options, top_k=args.top_k, self_check=not args.no_self_check,
                                           vision=vision)
                else:
                    result = baseline.predict(*options)
                output.write(json_line(result))
                output.flush()
            except (ValueError, KeyError, OSError, RuntimeError) as error:
                failures += 1
                trace["technical_failure"] = str(error)
                print(f"{row['instance_id']}: {error}", file=sys.stderr)
            visual = trace.get("visual_evidence")
            if visual and visual["status"] in {"error", "unavailable"}:
                print(f"{row['instance_id']}: PDF figure {visual['status']}: {visual['reason']}", file=sys.stderr)
            trace.update(calls=llm.calls, call_count=len(llm.calls))
            log.write(json_line(trace))
            log.flush()
    print(f"Output: {args.output}. Logs: {log_path}. Successful: {len(rows) - failures}/{len(rows)}")
    return int(bool(failures))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
