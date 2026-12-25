"""Worker groups, and worker addresses refused when they are saved."""
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_REPO = Path(__file__).resolve().parents[2]
_PACKAGE = "dist_worker_groups_testpkg"


class _Routes:
    def get(self, _path):
        return lambda handler: handler

    def post(self, _path):
        return lambda handler: handler


def _load_modules():
    for name in list(sys.modules):
        if name == _PACKAGE or name.startswith(f"{_PACKAGE}."):
            del sys.modules[name]
    for name, path in ((_PACKAGE, _REPO), (f"{_PACKAGE}.api", _REPO / "api")):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(routes=_Routes(), address="127.0.0.1", port=8188, loop=None)
    )
    previous = sys.modules.get("server")
    sys.modules["server"] = server
    try:
        config = __import__(f"{_PACKAGE}.utils.config", fromlist=["*"])
        logging_module = __import__(f"{_PACKAGE}.utils.logging", fromlist=["*"])
        routes = __import__(f"{_PACKAGE}.api.config_routes", fromlist=["*"])
    finally:
        if previous is None:
            sys.modules.pop("server", None)
        else:
            sys.modules["server"] = previous
    return config, logging_module, routes


config_module, logging_module, routes = _load_modules()


class _Request:
    headers = {}
    path = "/distributed/test"

    def __init__(self, payload=None):
        self._payload = payload

    async def json(self):
        return self._payload


def _pool(worker_id):
    return {"id": worker_id, "name": f"Pool {worker_id}", "type": "serverless",
            "provider": "runpod", "endpoint_id": "abc123", "enabled": False}


class _ConfigTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "gpu_config.json")
        for module in (config_module, logging_module):
            patcher = patch.object(module, "CONFIG_FILE", self.path)
            patcher.start()
            self.addCleanup(patcher.stop)
        config_module.invalidate_config_cache()
        self.addCleanup(config_module.invalidate_config_cache)
        self.keys = {"keyed"}
        store = types.SimpleNamespace(has=lambda worker_id: worker_id in self.keys)
        for name, value in (("_serverless_secret_store", lambda: store),
                            ("secret_store_supported", lambda: True)):
            patcher = patch.object(routes, name, value, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.write(workers=[
            {"id": "w1", "name": "GPU 1", "port": 8189, "type": "local", "enabled": True},
            {"id": 2, "name": "GPU 2", "port": 8190, "type": "local", "enabled": False},
            {"id": "old", "name": "Old", "host": "h?x", "port": 8188, "type": "remote", "enabled": False},
            _pool("keyed"), _pool("nokey"),
        ])

    def write(self, **changes):
        config = config_module.get_default_config()
        if os.path.exists(self.path):
            config = self.saved()
        config.update(changes)
        self.assertTrue(config_module.save_config(config))

    def saved(self):
        return json.loads(Path(self.path).read_text(encoding="utf-8"))

    def enabled(self):
        return {str(w["id"]) for w in self.saved()["workers"] if w.get("enabled")}

    async def call(self, endpoint, payload=None, status=200):
        response = await endpoint(_Request(payload))
        self.assertEqual(response.status, status, response.text)
        return json.loads(response.text)

    async def group(self, name="Local", **fields):
        return (await self.call(routes.save_group_endpoint, {"name": name, **fields}))["group"]


class SaveGroupTests(_ConfigTestCase):
    async def test_create_defaults_to_the_enabled_workers(self):
        group = await self.group("  Local only  ")
        self.assertEqual((group["name"], group["worker_ids"]), ("Local only", ["w1"]))
        self.assertTrue(group["id"])
        self.assertEqual(self.saved()["worker_groups"], [group])

    async def test_ids_are_stored_as_text_once_and_may_be_empty(self):
        self.assertEqual((await self.group("a", worker_ids=[2, "2", "w1"]))["worker_ids"], ["2", "w1"])
        self.assertEqual((await self.group("b", worker_ids=[]))["worker_ids"], [])

    async def test_update_changes_only_the_fields_given(self):
        group = await self.group("Local", worker_ids=["w1"])
        renamed = (await self.call(routes.save_group_endpoint,
                                   {"group_id": group["id"], "name": "LOCAL"}))["group"]
        self.assertEqual(renamed, {**group, "name": "LOCAL"})
        moved = (await self.call(routes.save_group_endpoint,
                                 {"group_id": group["id"], "worker_ids": ["2"]}))["group"]
        self.assertEqual(moved, {**renamed, "worker_ids": ["2"]})
        self.assertEqual(self.saved()["worker_groups"], [moved])

    async def test_refusals_change_nothing(self):
        await self.group("Local")
        other = await self.group("Other")
        before = self.saved()
        for payload, status in (
            ([], 400), ({}, 400), ({"worker_ids": []}, 400), ({"name": "   "}, 400), ({"name": 5}, 400),
            ({"name": "x" * 61}, 400), ({"name": " local "}, 400), ({"name": "n", "worker_ids": "w1"}, 400),
            ({"name": "n", "worker_ids": ["nope"]}, 400), ({"name": "n", "worker_ids": [True]}, 400),
            ({"group_id": other["id"], "name": "LOCAL"}, 400), ({"group_id": "nope", "name": "n"}, 404),
        ):
            with self.subTest(payload=payload):
                body = await self.call(routes.save_group_endpoint, payload, status)
                self.assertEqual(body["status"], "error")
                self.assertEqual(self.saved(), before)

    async def test_at_most_32_groups_and_a_malformed_list_counts_as_none(self):
        self.write(worker_groups=[{"id": str(i), "name": str(i), "worker_ids": []} for i in range(32)])
        await self.call(routes.save_group_endpoint, {"name": "one more"}, 400)
        self.write(worker_groups={"not": "a list"})
        self.assertNotIn("worker_groups", await self.call(routes.get_config_endpoint))
        await self.call(routes.apply_group_endpoint, {"group_id": "0"}, 404)
        self.assertEqual(self.saved()["worker_groups"], {"not": "a list"})
        group = await self.group("fresh")
        self.assertEqual(self.saved()["worker_groups"], [group])


class ApplyAndDeleteTests(_ConfigTestCase):
    async def test_apply_enables_exactly_the_members_that_may_be_enabled(self):
        group = await self.group("Cloud", worker_ids=["2", "keyed", "nokey", "old"])
        body = await self.call(routes.apply_group_endpoint, {"group_id": group["id"]})
        self.assertEqual(body["enabled_ids"], ["2", "old", "keyed"])
        self.assertEqual(body["skipped"], [{"id": "nokey", "name": "Pool nokey", "reason": "No API key is saved"}])
        self.assertEqual(self.enabled(), {"2", "old", "keyed"})

    async def test_apply_without_a_secret_store_and_with_deleted_members(self):
        self.write(worker_groups=[{"id": "g", "name": "g", "worker_ids": ["gone", "keyed", "w1"]}])
        with patch.object(routes, "secret_store_supported", lambda: False):
            body = await self.call(routes.apply_group_endpoint, {"group_id": "g"})
        self.assertEqual(body["enabled_ids"], ["w1"])
        self.assertIn("platform", body["skipped"][0]["reason"])

    async def test_apply_is_a_single_save(self):
        group = await self.group("Two", worker_ids=["2"])
        with patch.object(config_module, "save_config", wraps=config_module.save_config) as save:
            await self.call(routes.apply_group_endpoint, {"group_id": group["id"]})
        self.assertEqual(save.call_count, 1)

    async def test_empty_group_turns_every_worker_off(self):
        group = await self.group("Master only", worker_ids=[])
        await self.call(routes.apply_group_endpoint, {"group_id": group["id"]})
        self.assertEqual(self.enabled(), set())

    async def test_delete_group(self):
        group = await self.group()
        await self.call(routes.delete_group_endpoint, {"group_id": "nope"}, 404)
        await self.call(routes.delete_group_endpoint, {"group_id": group["id"]})
        self.assertEqual(self.saved()["worker_groups"], [])

    async def test_deleting_a_worker_removes_it_from_every_group(self):
        await self.group("a", worker_ids=["w1", "2"])
        await self.group("b", worker_ids=["2"])
        await self.call(routes.delete_worker_endpoint, {"worker_id": 2})
        self.assertEqual([g["worker_ids"] for g in self.saved()["worker_groups"]], [["w1"], []])


class BulkGroupTests(_ConfigTestCase):
    async def test_the_config_that_was_read_can_be_posted_back(self):
        # A deleted worker's id in a group and an old bad host must not block it.
        self.write(worker_groups=[{"id": "g", "name": "g", "worker_ids": ["gone"]}])
        config = await self.call(routes.get_config_endpoint)
        for pool in config["workers"][-2:]:
            pool.pop("api_key_configured")
        await self.call(routes.update_config_endpoint, config)
        self.assertEqual(self.saved()["worker_groups"], config["worker_groups"])

    async def test_bulk_save_checks_the_group_shape(self):
        ok = {"id": "g", "name": "g", "worker_ids": []}
        for groups in (
            "x", [1], [{**ok, "id": ""}], [{**ok, "name": " "}], [{**ok, "worker_ids": [1]}],
            [ok, {**ok, "name": "h"}], [ok, {**ok, "id": "h", "name": "G "}],
            [{**ok, "id": str(i), "name": str(i)} for i in range(33)],
        ):
            with self.subTest(groups=groups):
                await self.call(routes.update_config_endpoint, {"worker_groups": groups}, 400)
        self.assertNotIn("worker_groups", self.saved())
        await self.call(routes.update_config_endpoint, {"worker_groups": [ok]})


class SavedAddressTests(_ConfigTestCase):
    async def test_update_worker_refuses_a_bad_host_on_create_and_update(self):
        before = self.saved()
        for payload in (
            {"worker_id": "new", "name": "New", "port": 8199, "cuda_device": 0, "host": "h#x"},
            {"worker_id": "w1", "host": "user:s3cret@h?x"},
            {"worker_id": "w1", "host": "two words"},
        ):
            with self.subTest(payload=payload):
                body = await self.call(routes.update_worker_endpoint, payload, 400)
                self.assertIn("invalid address", body["message"])
                self.assertIn(payload.get("name", "GPU 1"), body["message"])
                self.assertNotIn("s3cret", body["message"])
                self.assertEqual(self.saved(), before)

    async def test_a_worker_with_an_old_bad_host_can_still_be_toggled(self):
        await self.call(routes.update_worker_endpoint, {"worker_id": "old", "enabled": True})
        self.assertIn("old", self.enabled())

    async def test_bulk_save_refuses_a_new_or_changed_bad_host(self):
        before = self.saved()
        for index, host in ((0, "h?x"), (2, "h#y")):
            with self.subTest(index=index):
                workers = self.saved()["workers"][:3]
                workers[index]["host"] = host
                body = await self.call(routes.update_config_endpoint, {"workers": workers}, 400)
                self.assertIn(workers[index]["name"], body["message"])
                self.assertEqual(self.saved(), before)

    async def test_bulk_save_keeps_hosts_as_given(self):
        added = {"id": "w9", "name": "R", "host": "http://h:9000/prefix/", "port": 9000, "type": "remote"}
        await self.call(routes.update_config_endpoint, {"workers": self.saved()["workers"] + [added]})
        self.assertEqual(self.saved()["workers"][-1]["host"], "http://h:9000/prefix/")


if __name__ == "__main__":
    unittest.main()
