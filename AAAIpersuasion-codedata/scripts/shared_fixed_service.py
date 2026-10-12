#!/usr/bin/env python3
"""Share unchanged LocalHFRunner inference through a loopback-only service.

One process holds Persuader/Persuadee on GPU0; a second holds Qwen3-14B
on GPU1. Each process serializes its requests, preserving seeded HF calls.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def worker(connection, paths, device, precision, max_input_tokens):
    from evaluation.runtime import LocalHFRunner
    try:
        import torch
        if precision != "bf16" or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Shared fixed models require BF16-capable CUDA")
        runners = {path: LocalHFRunner(path, device, precision, max_input_tokens)
                   for path in paths}
        for runner in runners.values():
            runner._load()
        connection.send({"ready": True})
    except Exception as exc:
        connection.send({"ready": False, "error": repr(exc)})
        return
    while True:
        try:
            request = connection.recv()
        except EOFError:
            return
        try:
            runner = runners[request["model_path"]]
            text, tokens = runner.generate(request["prompt"],
                max_new_tokens=request["max_new_tokens"],
                temperature=request["temperature"], top_p=request["top_p"],
                seed=request["seed"])
            connection.send({"model_path": request["model_path"], "precision": precision,
                             "text": text, "output_tokens": tokens,
                             "usage": dict(runner.last_usage)})
        except Exception as exc:
            connection.send({"error": type(exc).__name__ + ": " + str(exc)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18389)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    roles = config["roles"]
    groups = [([roles[r]["path"] for r in ("persuader", "persuadee")], "cuda:0"),
              ([roles["online_judge"]["path"]], "cuda:1")]
    assert roles["online_judge"]["path"] == roles["progress_scorer"]["path"]
    context = mp.get_context("spawn")
    processes, routes = [], {}
    server = ThreadingHTTPServer(("127.0.0.1", args.port), BaseHTTPRequestHandler)
    try:
        for paths, device in groups:
            parent, child = context.Pipe()
            process = context.Process(target=worker, args=(child, paths, device,
                config["inference"]["precision"], config["inference"]["max_input_tokens"]))
            process.start()
            processes.append(process)
            if not parent.poll(300):
                raise RuntimeError("Shared model worker startup timed out")
            ready = parent.recv()
            if not ready.get("ready"):
                raise RuntimeError(ready.get("error"))
            lock = threading.Lock()
            for path in paths:
                routes[path] = (parent, lock, process)

        class Handler(BaseHTTPRequestHandler):
            def reply(self, status, body):
                data = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path != "/health":
                    return self.reply(404, {"error": "Unknown route"})
                self.reply(200, {"status": "ready" if all(p.is_alive() for p in processes) else "failed",
                    "precision": config["inference"]["precision"],
                    "max_input_tokens": config["inference"]["max_input_tokens"],
                    "model_paths": list(routes), "worker_pids": [p.pid for p in processes]})

            def do_POST(self):
                try:
                    if self.path != "/generate":
                        return self.reply(404, {"error": "Unknown route"})
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 512 * 1024:
                        raise ValueError("Invalid request size")
                    request = json.loads(self.rfile.read(length))
                    if set(request) != {"model_path", "prompt", "max_new_tokens", "temperature", "top_p", "seed"}:
                        raise ValueError("Invalid generation schema")
                    if (not isinstance(request["prompt"], str)
                            or type(request["max_new_tokens"]) is not int
                            or not 1 <= request["max_new_tokens"] <= 4096
                            or type(request["temperature"]) not in (int, float)
                            or request["temperature"] < 0
                            or type(request["top_p"]) not in (int, float)
                            or not 0 < request["top_p"] <= 1
                            or (request["seed"] is not None and type(request["seed"]) is not int)):
                        raise ValueError("Invalid generation parameters")
                    connection, lock, process = routes[request["model_path"]]
                    with lock:
                        if not process.is_alive():
                            raise RuntimeError("Shared model worker is not alive")
                        connection.send(request)
                        body = connection.recv()
                    self.reply(500 if "error" in body else 200, body)
                except Exception as exc:
                    self.reply(500, {"error": type(exc).__name__ + ": " + str(exc)})

            def log_message(self, *args):
                pass

        server.RequestHandlerClass = Handler
        print(json.dumps({"status": "ready", "endpoint": f"http://127.0.0.1:{args.port}",
                          "workers": [p.pid for p in processes]}), flush=True)
        server.serve_forever()
    finally:
        server.server_close()
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)


if __name__ == "__main__":
    main()
