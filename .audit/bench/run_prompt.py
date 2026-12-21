"""Queue an API-format prompt on a ComfyUI-Distributed master and measure the run.

Runs with the Python that runs ComfyUI (standard library, Pillow and, if
present, psutil). Nothing here changes the ComfyUI install.

    python run_prompt.py --prompt ../prompts/usdu_sdxl.json --label branch \
        --set CKPT=sdxl.safetensors --set IMAGE=audit_input.png \
        --workers 1 --ports 8188,8189 --runs 3

Each run: POST /distributed/queue, wait for the prompt in /history, then save
every output image. While it runs, peak GPU memory (nvidia-smi, per GPU) and
peak RSS of the ComfyUI processes (psutil, by --ports or --pids) are sampled
every 0.2 s. One JSON line per run is appended to <out-dir>/runs.jsonl and the
images go to <out-dir>/<label>/run<N>/.

The first run after ComfyUI starts loads the models; report the later runs.
Distributed nodes get a new job id every run, so they run again each time
while the nodes above them (loaders, text encoders) stay cached.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from io import BytesIO
from pathlib import Path

try:
    import psutil
except ImportError:  # RSS sampling is skipped without it
    psutil = None

from PIL import Image


def http_json(url, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8") or "null")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"{url} answered HTTP {exc.code}: {body[:2000]}") from None


def http_bytes(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def gpu_memory_mib():
    """{gpu index: MiB used} from nvidia-smi, or {} when it is not available."""
    if shutil.which("nvidia-smi") is None:
        return {}
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    used = {}
    for line in out.strip().splitlines():
        index, mib = (part.strip() for part in line.split(","))
        used[index] = int(float(mib))
    return used


def pids_for_ports(ports):
    """{port: pid} of the processes listening on ``ports`` (needs psutil)."""
    found = {}
    if psutil is None or not ports:
        return found
    try:
        connections = psutil.net_connections(kind="tcp")
    except (psutil.AccessDenied, OSError):
        return found
    for conn in connections:
        if conn.status == psutil.CONN_LISTEN and conn.laddr and conn.laddr.port in ports and conn.pid:
            found.setdefault(conn.laddr.port, conn.pid)
    return found


def rss_mib(pid):
    try:
        return psutil.Process(pid).memory_info().rss / 2**20
    except (psutil.Error, OSError):
        return None


class Sampler(threading.Thread):
    """Peak GPU memory per GPU and peak RSS per process while a run is going."""

    def __init__(self, pids, interval=0.2):
        super().__init__(daemon=True)
        self.pids = pids
        self.interval = interval
        self.stop_event = threading.Event()
        self.gpu_peak = {}
        self.rss_peak = {}

    def sample(self):
        for index, mib in gpu_memory_mib().items():
            self.gpu_peak[index] = max(mib, self.gpu_peak.get(index, 0))
        for name, pid in self.pids.items():
            value = rss_mib(pid) if psutil is not None else None
            if value is not None:
                self.rss_peak[name] = max(value, self.rss_peak.get(name, 0.0))

    def run(self):
        while not self.stop_event.is_set():
            self.sample()
            self.stop_event.wait(self.interval)
        self.sample()


class Prober(threading.Thread):
    """How long a server takes to answer GET /system_stats while a run is going.

    A long answer means the server's event loop was blocked (UI and websocket
    freeze). Records the slowest answer and the 95th percentile, in ms.
    """

    def __init__(self, base_url, interval=0.1):
        super().__init__(daemon=True)
        self.url = base_url.rstrip("/") + "/system_stats"
        self.interval = interval
        self.stop_event = threading.Event()
        self.latencies = []
        self.failures = 0

    def run(self):
        while not self.stop_event.is_set():
            started = time.perf_counter()
            try:
                with urllib.request.urlopen(self.url, timeout=30) as response:
                    response.read()
                self.latencies.append((time.perf_counter() - started) * 1000)
            except (urllib.error.URLError, OSError):
                self.failures += 1
            self.stop_event.wait(self.interval)

    def result(self):
        if not self.latencies:
            return {"answers": 0, "failures": self.failures}
        ordered = sorted(self.latencies)
        return {"answers": len(ordered), "failures": self.failures,
                "max_ms": round(ordered[-1], 1),
                "p95_ms": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], 1)}


def pixel_sha256(png_bytes):
    """Hash of the decoded pixels (mode, size, data), not of the PNG file and its metadata."""
    image = Image.open(BytesIO(png_bytes))
    image.load()
    digest = hashlib.sha256()
    digest.update(f"{image.mode}:{image.size[0]}x{image.size[1]}:".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def load_prompt(path, substitutions):
    text = Path(path).read_text(encoding="utf-8")
    for key, value in substitutions.items():
        # A placeholder that is a whole JSON value takes a number or true/false
        # as such ("{{SCALE}}" with SCALE=2 becomes 2).
        try:
            typed = json.loads(value)
        except ValueError:
            typed = None
        if isinstance(typed, (int, float, bool)):
            text = text.replace('"{{' + key + '}}"', json.dumps(typed))
        # JSON-escape the value, so Windows paths with backslashes stay valid.
        text = text.replace("{{" + key + "}}", json.dumps(value)[1:-1])
    if "{{" in text:
        start = text.index("{{")
        raise SystemExit(f"{path}: no --set value for {text[start:text.index('}}', start) + 2]}")
    prompt = json.loads(text)
    prompt.pop("_comment", None)
    return prompt


def wait_for_history(master, prompt_id, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        history = http_json(f"{master}/history/{urllib.parse.quote(prompt_id)}")
        record = (history or {}).get(prompt_id)
        if record and record.get("status", {}).get("completed") is not None:
            if record["status"].get("status_str") in ("success", "error"):
                return record
        time.sleep(0.25)
    raise SystemExit(f"Prompt {prompt_id} did not finish within {timeout} s")


def save_outputs(master, record, run_dir):
    outputs = []
    run_dir.mkdir(parents=True, exist_ok=True)
    for node_id, node_output in sorted(record.get("outputs", {}).items()):
        for index, image in enumerate(node_output.get("images", [])):
            query = urllib.parse.urlencode({
                "filename": image["filename"],
                "subfolder": image.get("subfolder", ""),
                "type": image.get("type", "output"),
            })
            data = http_bytes(f"{master}/view?{query}")
            name = f"node{node_id}_{index:03d}.png"
            (run_dir / name).write_bytes(data)
            outputs.append({"file": name, "pixel_sha256": pixel_sha256(data)})
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--master", default="http://127.0.0.1:8188")
    parser.add_argument("--prompt", required=True, help="API-format prompt with {{KEY}} placeholders")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--workers", default="", help="comma-separated worker ids from the Distributed panel; empty for none")
    parser.add_argument("--delegate-master", action="store_true", help="master only collects, it renders nothing")
    parser.add_argument("--label", required=True, help="for example base or branch")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--ports", default="", help="ports of the master and workers, to sample their RSS")
    parser.add_argument("--pids", default="", help="name=pid pairs, if --ports cannot find the processes")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "runs"))
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--probe", default="", help="comma-separated base URLs whose /system_stats answer time is "
                        "measured every 0.1 s during each run, e.g. http://127.0.0.1:8188,http://127.0.0.1:8189")
    args = parser.parse_args()

    master = args.master.rstrip("/")
    substitutions = dict(item.split("=", 1) for item in args.set)
    prompt = load_prompt(args.prompt, substitutions)
    workers = [w.strip() for w in args.workers.split(",") if w.strip()]
    ports = {int(p) for p in args.ports.split(",") if p.strip()}
    pids = {f"port {port}": pid for port, pid in pids_for_ports(ports).items()}
    for item in filter(None, args.pids.split(",")):
        name, pid = item.split("=", 1)
        pids[name] = int(pid)
    if ports and len(pids) < len(ports):
        print(f"warning: found processes only for {sorted(pids)}; RSS is not sampled for the rest", file=sys.stderr)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for run in range(1, args.runs + 1):
        gpu_before = gpu_memory_mib()
        rss_before = {name: rss_mib(pid) for name, pid in pids.items()} if psutil else {}
        sampler = Sampler(pids)
        sampler.start()
        probers = [Prober(url) for url in filter(None, (u.strip() for u in args.probe.split(",")))]
        for prober in probers:
            prober.start()
        started = time.perf_counter()
        queued = http_json(f"{master}/distributed/queue", {
            "prompt": prompt,
            "client_id": f"audit-{uuid.uuid4().hex[:8]}",
            "enabled_worker_ids": workers,
            "delegate_master": bool(args.delegate_master),
            "auto_prepare": True,
        })
        prompt_id = queued.get("prompt_id")
        if not prompt_id:
            raise SystemExit(f"/distributed/queue did not return a prompt_id: {queued}")
        record = wait_for_history(master, prompt_id, args.timeout)
        seconds = time.perf_counter() - started
        sampler.stop_event.set()
        sampler.join()
        for prober in probers:
            prober.stop_event.set()
            prober.join()
        time.sleep(2.0)  # let ComfyUI settle before reading what it still holds
        result = {
            "label": args.label,
            "prompt": Path(args.prompt).name,
            "settings": substitutions,
            "workers": workers,
            "run": run,
            "prompt_id": prompt_id,
            "status": record["status"].get("status_str"),
            "seconds": round(seconds, 2),
            "gpu_mib_before": gpu_before,
            "gpu_mib_peak": sampler.gpu_peak,
            "gpu_mib_after": gpu_memory_mib(),
            "rss_mib_before": {k: round(v, 1) for k, v in rss_before.items() if v is not None},
            "rss_mib_peak": {k: round(v, 1) for k, v in sampler.rss_peak.items()},
            "outputs": save_outputs(master, record, out_dir / args.label / f"run{run}"),
        }
        if probers:
            result["probe"] = {prober.url.rsplit("/", 1)[0]: prober.result() for prober in probers}
        if result["status"] != "success":
            result["messages"] = record["status"].get("messages", [])[-5:]
        with (out_dir / "runs.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result) + "\n")
        print(json.dumps({k: result[k] for k in ("label", "run", "status", "seconds", "gpu_mib_peak", "rss_mib_peak", "probe")
                          if k in result}))
        print(f"  {len(result['outputs'])} image(s); first pixel sha256: "
              f"{result['outputs'][0]['pixel_sha256'] if result['outputs'] else '-'}")


if __name__ == "__main__":
    main()
