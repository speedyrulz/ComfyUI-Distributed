"""Check that a running master or worker refuses Distributed settings requests from other websites.

    python guard_check.py http://127.0.0.1:8189

Sends requests the way a browser on another website would (Origin and
Sec-Fetch-Site headers) and the way ComfyUI's own page and the master do. The
only write is update_setting with the "debug" value the server already has.
Prints one line per check and exits 1 if any check fails.
"""
import json
import sys
import urllib.error
import urllib.request


def call(base, path, method="GET", headers=None, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return response.status, response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def main():
    base = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8188"
    status, body = call(base, "/distributed/config")
    if status != 200:
        sys.exit(f"GET /distributed/config without headers answered {status}: {body[:300]}")
    debug = bool(json.loads(body).get("settings", {}).get("debug", False))
    same_setting = {"key": "debug", "value": debug}
    evil = {"Origin": "http://evil.example"}
    checks = [
        ("GET config, no browser headers (the master, curl)", "GET", "/distributed/config", {}, None, 200),
        ("GET config, own page (Sec-Fetch-Site: same-origin)", "GET", "/distributed/config",
         {"Sec-Fetch-Site": "same-origin", "Origin": base}, None, 200),
        ("GET config, Origin equal to this server", "GET", "/distributed/config", {"Origin": base}, None, 200),
        ("GET config from another website (Origin)", "GET", "/distributed/config", evil, None, 403),
        ("GET config from another website (Sec-Fetch-Site)", "GET", "/distributed/config",
         {"Sec-Fetch-Site": "cross-site"}, None, 403),
        ("GET config from a sandboxed page (Origin: null)", "GET", "/distributed/config", {"Origin": "null"}, None, 403),
        ("POST update_setting from another website", "POST", "/distributed/config/update_setting", evil, same_setting, 403),
        ("POST launch_worker from another website", "POST", "/distributed/launch_worker", evil, {"worker_id": "audit-none"}, 403),
        ("POST tunnel/start from another website", "POST", "/distributed/tunnel/start",
         {"Sec-Fetch-Site": "cross-site"}, {}, 403),
        ("POST update_setting, no browser headers (same value)", "POST", "/distributed/config/update_setting",
         {}, same_setting, 200),
        ("GET network_info, no browser headers", "GET", "/distributed/network_info", {}, None, 200),
    ]
    failed = 0
    for name, method, path, headers, body, expected in checks:
        status, text = call(base, path, method, headers, body)
        ok = status == expected
        failed += not ok
        detail = ""
        if status == 403:
            detail = f" - {json.loads(text).get('error', text)[:120]}" if text.startswith("{") else ""
        elif path == "/distributed/network_info" and status == 200:
            info = json.loads(text)
            detail = f" - recommended_ip={info.get('recommended_ip')}"
        elif not ok:
            detail = f" - {text[:200]}"
        print(f"{'PASS' if ok else 'FAIL'}  {status} (want {expected})  {name}{detail}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
