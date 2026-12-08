# *****************************************************************************
# CLI Script to Query Ollama locally or remotely
# *****************************************************************************

import argparse
import json
import os
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv

load_dotenv(override=True)

OLLAMA_LOCAL_HOST = os.getenv("OLLAMA_REMOTE_HOST")
OLLAMA_REMOTE_HOST = os.getenv("OLLAMA_REMOTE_HOST")
OLLAMA_LOCAL_MODEL = os.getenv("OLLAMA_LOCAL_MODEL", "qwen3.6:27b")
OLLAMA_REMOTE_MODEL = os.getenv("OLLAMA_REMOTE_MODEL", "qwen3.8:27b")


def ask(prompt: str, model: str, host: str,
        verbose: bool = True) -> dict:
    started = perf_counter()
    url = f"{host.rstrip('/')}/api/chat"
    print(f"\nQuerying Ollama at {url} with model {model}\n")
    request = Request(
        url,
        data=json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urlopen(request, timeout=600) as response:
            result = json.load(response)

    except HTTPError as error:
        result = {"error": f"HTTP {error.code}"}
        # detail = error.read().decode("utf-8", errors="replace")
        # parser.exit(1, f"Ollama HTTP {error.code}: {detail}\n")

    except (URLError, TimeoutError, ValueError) as error:
        result = {"error": str(error)}
        # parser.exit(1, f"Ollama request failed: {error}\n")

    if verbose:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        prompt_tokens = result.get("prompt_eval_count")
        generated_tokens = result.get("eval_count")
        if prompt_tokens is not None and generated_tokens is not None:
            print(f"Total tokens: {prompt_tokens + generated_tokens}")
        duration = (perf_counter() - started) / 60
        print(f"Total execution time: {duration:.3f} min")

    return result


# -------------------------------------------------------------------------
# CLI Arguments
# -------------------------------------------------------------------------

MODULE_DESCRIPTION = 'Test asking Ollama a question locally or remotely'

parser = argparse.ArgumentParser(description=MODULE_DESCRIPTION)

parser.add_argument('--prompt', metavar='prompt', type=str,
                    required=False,
                    default="What is the capital of France?",
                    help='Prompt to ask Ollama')

parser.add_argument('--mode', metavar='mode', type=str,
                    required=False, default='local',
                    help='Mode for Ollama (local or remote)')

parser.add_argument('--host', metavar='host', type=str,
                    required=False, default=None,
                    help='Host for Ollama (e.g., http://127.0.0.1:11434)')

parser.add_argument('--model', metavar='model', type=str,
                    required=False, default=None,
                    help='Model for Ollama (e.g., qwen3.6:27b)')

parser.add_argument('--verbose', metavar='verbose', type=bool,
                    required=False, default=True,
                    help='Enable verbose output (e.g., true or false)')


# -------------------------------------------------------------------------


def main() -> dict:
    args = parser.parse_args()
    prompt, verbose = args.prompt, args.verbose
    host, mode, model, = args.host, args.mode, args.model

    # If no host is provided, determine the host and model based on the mode
    if not host:
        if mode == 'local':
            host = OLLAMA_LOCAL_HOST
            model = model or OLLAMA_LOCAL_MODEL

        elif mode == 'remote':
            host = OLLAMA_REMOTE_HOST
            model = model or OLLAMA_REMOTE_MODEL

        else:
            parser.error("Mode must be either 'local' or 'remote'")
            return {}

    if host is not None:

        # Ensure fully qualified URL for the host
        host = f"http://{host}" if "://" not in host else host

        # Query Ollama with the given prompt, model, and host
        result = ask(prompt, model, host, verbose=verbose)

        return result

    return {}


if __name__ == "__main__":
    main()
