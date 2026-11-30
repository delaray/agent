#!/usr/bin/env python3
"""Send one prompt to local Ollama and print the full response."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv


def main() -> None:
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", default="What is the capital of France?")
    args = parser.parse_args()

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    model = os.getenv("OLLAMA_LOCAL_MODEL") or os.getenv("OLLAMA_DEFAULT_MODEL")
    if not model:
        parser.exit(1, "Set OLLAMA_LOCAL_MODEL in the repository .env file.\n")
    model = model.removeprefix("ollama_chat/").removeprefix("ollama/")

    host = os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434"
    if "://" not in host:
        host = f"http://{host}"
    request = Request(
        f"{host.rstrip('/')}/api/chat",
        data=json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": args.prompt}],
            "stream": False,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urlopen(request, timeout=600) as response:
            result = json.load(response)
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        parser.exit(1, f"Ollama HTTP {error.code}: {detail}\n")
    except (URLError, TimeoutError, ValueError) as error:
        parser.exit(1, f"Ollama request failed: {error}\n")

    print(json.dumps(result, indent=2, ensure_ascii=False))
    prompt_tokens = result.get("prompt_eval_count")
    generated_tokens = result.get("eval_count")
    if prompt_tokens is not None and generated_tokens is not None:
        print(f"Total tokens: {prompt_tokens + generated_tokens}")
    if (duration := result.get("total_duration")) is not None:
        print(f"Ollama processing time: {duration / 1e9:.3f} s")
    print(f"Total execution time: {perf_counter() - started:.3f} s")


if __name__ == "__main__":
    main()
