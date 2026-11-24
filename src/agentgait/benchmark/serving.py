"""Run an OpenAI-compatible LLM server (vLLM) next to the notebook, for the LLM-based baselines.

vLLM pins its own PyTorch build, so it is installed into a separate virtual environment and run as a subprocess:
the notebook's PyTorch (and everything already trained in it) is left untouched.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


class Server:
    def __init__(self, proc: subprocess.Popen, base_url: str, model: str, log_path: str):
        self.proc, self.base_url, self.model, self.log_path = proc, base_url, model, log_path

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def log_tail(self, n: int = 25) -> str:
        """The error lines from the whole log (the root cause is usually far above the last traceback), then
        the last ``n`` lines."""
        try:
            lines = Path(self.log_path).read_text(errors="replace").splitlines()
        except OSError:
            return ""
        keys = ("Error", "error:", "memory", "Memory", "CUDA", "KV cache", "max_model_len", "not supported")
        errs = [ln for ln in lines[:-n] if any(k in ln for k in keys) and "Traceback" not in ln][-12:]
        return "\n".join((["--- error lines ---", *errs, "--- last lines ---"] if errs else []) + lines[-n:])


def _ready(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=5) as r:
            return bool(json.loads(r.read()).get("data"))
    except (OSError, ValueError):
        return False


def start_openai_server(cmd: list[str], port: int, model: str, log_path: str = "llm_server.log",
                        timeout: float = 3600.0, env: dict | None = None) -> Server:
    """Start ``cmd`` (any OpenAI-compatible server) and wait until /v1/models answers.
    Raises RuntimeError with the server's log tail if it exits or never becomes ready."""
    log = open(log_path, "w")  # noqa: SIM115 - must outlive this function: the server writes to it
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})
    server = Server(proc, f"http://127.0.0.1:{port}/v1", model, log_path)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}:\n{server.log_tail()}")
        if _ready(server.base_url):
            return server
        time.sleep(5)
    server.stop()
    raise RuntimeError(f"server not ready after {timeout:.0f}s:\n{server.log_tail()}")


def ensure_vllm(venv: str = "/content/vllm-env") -> str:
    """Install vLLM into its own virtual environment (once). Returns the path of the ``vllm`` executable."""
    exe = Path(venv) / "bin" / "vllm"
    if not exe.exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        uv = [sys.executable, "-m", "uv"]
        subprocess.run([*uv, "venv", venv, "--python", "3.12", "-q"], check=True)
        subprocess.run([*uv, "pip", "install", "-q", "--python", str(Path(venv) / "bin" / "python"), "vllm"], check=True)
    return str(exe)


def fit_gpu_memory(requested: float, margin_gb: float = 3.0) -> float:
    """vLLM refuses to start if ``requested`` x total GPU memory is more than what is free. The notebook's own
    PyTorch (world models just trained, cached blocks) holds some, so free its cache and ask only for what is
    actually available, leaving ``margin_gb`` for the notebook to keep working while vLLM runs. Raises with a
    clear message when too little is free to serve anything."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return requested
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    fits = (free - margin_gb * 2**30) / total
    if fits < 0.35:
        raise RuntimeError(f"only {free / 2**30:.1f} of {total / 2**30:.0f} GB GPU memory free: release models "
                           "held by the notebook (e.g. release_hf_models(), del model) before starting vLLM")
    return round(min(requested, fits), 3)


def start_vllm(model: str, port: int = 8000, gpu_memory_utilization: float = 0.90, max_model_len: int = 16384,
               max_num_seqs: int = 64, venv: str = "/content/vllm-env", log_path: str = "/content/vllm.log",
               extra_args: list[str] | None = None, timeout: float = 3600.0) -> Server:
    """Serve ``model`` with vLLM (e.g. ``openai/gpt-oss-120b`` on one A100-80GB). Free the notebook's GPU memory
    first (``release_hf_models()``). Model download is included in ``timeout``."""
    exe = ensure_vllm(venv)
    gpu_memory_utilization = fit_gpu_memory(gpu_memory_utilization)
    cmd = [exe, "serve", model, "--port", str(port), "--gpu-memory-utilization", str(gpu_memory_utilization),
           "--max-model-len", str(max_model_len), "--max-num-seqs", str(max_num_seqs), *(extra_args or [])]
    return start_openai_server(cmd, port, model, log_path, timeout)
