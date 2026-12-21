"""Small controls for the local test run, so no shell-specific curl quoting is needed.

    python ctl.py wait http://127.0.0.1:8189            wait until ComfyUI answers (up to 300 s)
    python ctl.py launch http://127.0.0.1:8188 <id>     launch a local worker, as the panel's Launch does
    python ctl.py stop http://127.0.0.1:8188 <id>       stop a launched worker
    python ctl.py timed-stop http://127.0.0.1:8188 <id> stop it while timing other requests to the master
    python ctl.py clear-vram http://127.0.0.1:8189      press "Clear worker VRAM" for one instance
    python ctl.py workers http://127.0.0.1:8188         list the workers in the Distributed panel
"""
import json
import sys
import threading
import time
import urllib.error
import urllib.request


def call(url, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                     method="GET" if body is None else "POST")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status, text = response.status, response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        status, text = exc.code, exc.read().decode("utf-8", errors="replace")
    return status, text, time.perf_counter() - started


def wait(url, limit=300.0):
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        try:
            if call(url.rstrip("/") + "/prompt", timeout=5)[0] == 200:
                print(f"{url} is up")
                return 0
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(1.0)
    print(f"{url} did not answer within {limit:.0f} s")
    return 1


def timed_stop(master, worker_id):
    """Stop a worker; meanwhile ask the master for /system_stats every 0.1 s."""
    latencies = []
    done = threading.Event()

    def probe():
        while not done.is_set():
            try:
                latencies.append(call(master + "/system_stats", timeout=30)[2])
            except (urllib.error.URLError, OSError):
                latencies.append(float("inf"))
            time.sleep(0.1)

    thread = threading.Thread(target=probe, daemon=True)
    thread.start()
    time.sleep(0.5)
    status, text, seconds = call(master + "/distributed/stop_worker", {"worker_id": worker_id}, timeout=120)
    done.set()
    thread.join()
    print(f"stop_worker answered {status} in {seconds:.2f} s: {text[:200]}")
    print(f"other master requests while stopping: {len(latencies)}, slowest {max(latencies):.2f} s")
    return 0 if status == 200 else 1


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    command, url = argv[0], argv[1].rstrip("/")
    if command == "wait":
        return wait(url)
    if command == "launch":
        status, text, _ = call(url + "/distributed/launch_worker", {"worker_id": argv[2]}, timeout=120)
    elif command == "stop":
        status, text, _ = call(url + "/distributed/stop_worker", {"worker_id": argv[2]}, timeout=120)
    elif command == "timed-stop":
        return timed_stop(url, argv[2])
    elif command == "clear-vram":
        status, text, _ = call(url + "/distributed/clear_memory", {})
    elif command == "workers":
        status, text, _ = call(url + "/distributed/config")
        if status == 200:
            for worker in json.loads(text).get("workers", []):
                print(f"id={worker.get('id')} name={worker.get('name')} type={worker.get('type', 'local')} "
                      f"port={worker.get('port')} cuda_device={worker.get('cuda_device')} enabled={worker.get('enabled')}")
            return 0
    else:
        sys.exit(__doc__)
    print(f"{status}: {text[:500]}")
    return 0 if status < 400 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
