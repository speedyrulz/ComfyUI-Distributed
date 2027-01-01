"""Real policy files, no calls to providers or managed processes."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("worker_policy", Path(__file__).parents[1] / "utils/worker_policy.py")
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)

LOCAL = dict(id="gpu", type="local", host="old-browser-name", port=8191, cuda_device="1", enabled=True)
LAN = dict(id="lan", type="remote", host="studio.lan", port=8188, enabled=True)
POD = dict(id="pod", type="cloud", host="abc-8188.proxy.runpod.net", port=443, enabled=True)
POOL = dict(id="pool", type="serverless", endpoint_id="prod", enabled=True)


@pytest.fixture
def owner(tmp_path, monkeypatch):
    path = tmp_path / "grants.json"
    monkeypatch.setenv("COMFYUI_DISTRIBUTED_POLICY", str(path))
    path.touch(mode=0o600)
    return path


def save(path, *workers, **options):
    data = dict(version=1, workers=[policy.profile(w) for w in workers], **options)
    path.write_text(json.dumps(data))
    return data


def test_preview_neither_approves_nor_leaks_credentials(owner):
    cfg = {"workers": [LOCAL, LAN, POD, dict(POOL, api_key="private-test-key")], "worker_policy": {"allow_tunnel": True}}
    original = copy.deepcopy(cfg)
    preview = policy.review(cfg)
    assert "private-test-key" not in json.dumps(preview)
    assert not preview["allow_tunnel"] and owner.read_bytes() == b""
    assert all(w["state"] == "needs_approval" for w in preview["workers"])
    assert policy.select(cfg, [])["workers"] == []
    assert policy.select(cfg, None)["workers"] == []
    owner.write_text(json.dumps(preview["example"]))
    assert len(policy.select(cfg, None)["workers"]) == 4
    assert cfg == original
    owner.unlink()
    with pytest.raises(ValueError, match="approval"):
        policy.select(cfg, ["lan", "pod"])


def test_effective_profile_and_typed_legacy(owner):
    assert policy.worker_origin(LOCAL) == "http://127.0.0.1:8191"
    assert policy.worker_origin(POD) == "https://abc-8188.proxy.runpod.net"
    assert policy.worker_origin(LAN) == "http://studio.lan:8188"
    save(owner, LOCAL, LAN, POD)
    policy.require_launch(dict(LOCAL, name="renamed", vram_mode="lowvram"))
    for changes in [dict(allow_lan=True), dict(port=8192), dict(cuda_device=2), dict(type="remote")]:
        with pytest.raises(ValueError):
            policy.require_launch(dict(LOCAL, **changes))
    for worker in [dict(LAN, port=8189), dict(POD, host="different.proxy.runpod.net")]:
        with pytest.raises(ValueError):
            policy.select({"workers": [worker]}, [worker["id"]])
    legacy = dict(LOCAL, extra_args="--listen --lowvram --disable-smart-memory")
    assert policy.launch_args(legacy) == ["--listen", "0.0.0.0", "--lowvram", "--disable-smart-memory"]
    with pytest.raises(ValueError):
        policy.require_launch(legacy)
    save(owner, legacy)
    policy.require_launch(legacy)
    for changes in [dict(extra_args="--custom"), dict(extra_args="--lowvram --novram"), dict(allow_lan=1), dict(disable_smart_memory="false")]:
        with pytest.raises(ValueError):
            policy.launch_args(dict(LOCAL, **changes))
    assert policy.review({"workers": [dict(LOCAL, extra_args="--custom")]})["workers"][0]["state"] == "review"


def test_paid_disabled_explicit_mixed_implicit_and_credential_scope(owner):
    save(owner, POOL, LAN)
    cfg = {"workers": [dict(POOL, enabled=False), dict(LAN, enabled=False)]}
    assert policy.select(cfg, None)["workers"] == []
    assert policy.select(cfg, ["lan"])["workers"][0]["id"] == "lan"
    with pytest.raises(ValueError, match="disabled"):
        policy.select(cfg, ["lan", "pool"])
    slot = dict(POOL, pool_id="pool", id="serverless:pool:1")
    with pytest.raises(ValueError, match="disabled"):
        policy.authorize_pool(slot, paid=True, config=cfg)
    policy.authorize_pool(slot, paid=False, config=cfg)
    cfg["workers"][0].update(enabled=True, endpoint_id="replacement")
    with pytest.raises(ValueError):
        policy.authorize_pool(slot, paid=True, config=cfg)
    save(owner, cfg["workers"][0])
    with pytest.raises(ValueError):
        policy.authorize_pool(slot, paid=True, config=cfg)


def test_invalid_policy_no_implicit_authority(owner):
    local = policy.profile(LOCAL)
    for body in ["{", '{"version":1,"version":1}', json.dumps(dict(version=1, allow_tunnel=1)),
                 json.dumps(dict(version=1, workers=[local, local])), json.dumps(dict(version=1, workers=[dict(local, launch="yes")])),
                 json.dumps(dict(version=1, workers=[dict(local, port=True)])), json.dumps(dict(version=2, workers=[local]))]:
        owner.write_text(body)
        with pytest.raises(ValueError):
            policy.require_launch(LOCAL)
        assert not policy.review({"workers": [LOCAL]})["allow_tunnel"]
    save(owner, LOCAL)
    with pytest.raises(ValueError):
        policy.select({"workers": [LOCAL, LOCAL]}, ["gpu"])


def test_approved_callbacks_and_transport_are_separate(owner):
    cfg = {"workers": [LAN, POD]}
    save(owner, LAN, POD, callbacks=["https://return.example"])
    policy.require_callback("https://return.example")
    policy.require_transport("ws://studio.lan:8188", cfg)
    policy.require_transport("https://abc-8188.proxy.runpod.net", cfg)
    with pytest.raises(ValueError):
        policy.require_transport("https://return.example", cfg)
    with pytest.raises(ValueError):
        policy.require_callback("http://studio.lan:8188")
    with pytest.raises(ValueError):
        policy.require_transport("http://studio.lan:8188", {"workers": [dict(LAN, port=8191)]})
    for raw in ["http://user@studio.lan", "https://example.org/other", "file:///path", "http://host?query", "http://a:0"]:
        with pytest.raises(ValueError):
            policy.origin(raw)


def test_without_a_policy_file_nothing_is_gated(tmp_path, monkeypatch):
    monkeypatch.delenv("COMFYUI_DISTRIBUTED_POLICY", raising=False)
    monkeypatch.setattr(policy, "DEFAULT_PATH", tmp_path / "none" / "workers.json")
    config = {"workers": [LOCAL, LAN, dict(POOL, enabled=False)]}
    assert not policy.enforced() and not policy.review(config)["enforced"]
    assert policy.select(config, ["lan", "unknown"]) is config
    policy.require_launch(dict(LOCAL, extra_args="--custom"))
    policy.require_tunnel()
    policy.require_current(LAN)
    policy.require_transport("http://anywhere.lan", config)
    policy.require_callback("http://anywhere.lan")
    # A pool that is off, or points elsewhere by now, takes no paid work in any case.
    with pytest.raises(ValueError, match="disabled"):
        policy.authorize_pool(config["workers"][2], paid=True, config=config)
    with pytest.raises(ValueError, match="changed"):
        policy.authorize_pool(dict(POOL, endpoint_id="other"), paid=True, config={"workers": [POOL]})


@pytest.mark.parametrize("damage", ["empty", "invalid", "folder", "dangling link", "unreadable parent"])
def test_a_policy_that_cannot_be_used_blocks_instead_of_turning_approvals_off(tmp_path, monkeypatch, damage):
    monkeypatch.delenv("COMFYUI_DISTRIBUTED_POLICY", raising=False)
    path = tmp_path / "workers.json"
    monkeypatch.setattr(policy, "DEFAULT_PATH", path)
    if damage == "folder":
        path.mkdir()
    elif damage == "dangling link":
        try:
            path.symlink_to(tmp_path / "gone.json")
        except OSError:
            pytest.skip("Symlinks are not available here")
    elif damage == "unreadable parent":
        monkeypatch.setattr(policy.os, "lstat", lambda _path: (_ for _ in ()).throw(PermissionError()))
    else:
        path.write_text("{" if damage == "invalid" else "")
    assert policy.enforced()
    with pytest.raises(policy.WorkerPermissionError):
        policy.require_launch(LOCAL)
    with pytest.raises(policy.WorkerPermissionError):
        policy.require_tunnel()
    with pytest.raises(policy.WorkerPermissionError):
        policy.require_callback("http://master.lan")
    with pytest.raises(policy.WorkerPermissionError):
        policy.select({"workers": [LAN]}, ["lan"])


def test_a_login_in_the_address_is_neither_needed_nor_shown_in_the_grant(owner):
    for host in ["user:private-pass@studio.lan", "http://user:private-pass@studio.lan:8188"]:
        worker = dict(LAN, host=host)
        assert policy.profile(worker) == policy.profile(LAN)
        assert "private-pass" not in json.dumps(policy.review({"workers": [worker]}))
        save(owner, LAN)
        assert policy.select({"workers": [worker]}, ["lan"])["workers"][0]["host"] == host
    assert policy.worker_origin(dict(LAN, host="studio.lan@other.lan")) == "http://other.lan:8188"
