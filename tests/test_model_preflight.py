"""Workers missing a model the workflow names are found before anything is dispatched."""
import asyncio
import importlib.util
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
PKG = "dist_model_preflight_testpkg"


class Response:
    def __init__(self, payload, status=200):
        self._payload, self.status = payload, status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    async def json(self):
        return self._payload


class FakeSession:
    """``info[worker][class_type]`` is that worker's /object_info entry (absent: HTTP 404)."""

    def __init__(self, info):
        self.info, self.requests = info, []

    def get(self, url, **_):
        worker, _, tail = url.removeprefix("http://").partition("/object_info/")
        self.requests.append((worker, tail))
        entry = self.info.get(worker, {}).get(tail)
        if entry is None:
            return Response({}, status=404)
        return Response({tail: entry})


def load(holder):
    for name in list(sys.modules):
        if name == PKG or name.startswith(PKG + "."):
            del sys.modules[name]
    for name, path in ((PKG, ROOT), (PKG + ".utils", ROOT / "utils"), (PKG + ".api", ROOT / "api"),
                       (PKG + ".api.orchestration", ROOT / "api" / "orchestration")):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    logs = []
    logging = types.ModuleType(PKG + ".utils.logging")
    logging.debug_log = lambda *a, **k: None
    logging.log = logs.append
    sys.modules[logging.__name__] = logging
    network = types.ModuleType(PKG + ".utils.network")
    network.build_worker_url = lambda worker, endpoint="": f"http://{worker['id']}{endpoint}"

    async def get_client_session():
        return holder["session"]

    network.get_client_session = get_client_session
    sys.modules[network.__name__] = network
    spec = importlib.util.spec_from_file_location(PKG + ".api.orchestration.model_preflight",
                                                  ROOT / "api/orchestration/model_preflight.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.logs = logs
    return module


def checkpoint_info(*names):
    return {"input": {"required": {"ckpt_name": [list(names)], "seed": ["INT", {}]}}}


PROMPT = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "flux.safetensors"}},
    "2": {"class_type": "LoadImage", "inputs": {"image": "uploaded.png"}},       # media sync's job
    "3": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "seed": 5}},   # links and numbers ignored
}


class PreflightTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.holder = {}
        self.pf = load(self.holder)
        self.pf._cache.clear()
        self.workers = [{"id": "w1"}, {"id": "w2"}]

    def serve(self, **per_worker):
        self.holder["session"] = FakeSession(per_worker)
        return self.holder["session"]

    async def run_preflight(self, policy="skip", prompt=PROMPT):
        return await self.pf.preflight_workers(self.workers, lambda worker: prompt, policy)

    async def test_worker_missing_a_checkpoint_is_skipped_and_the_other_kept(self):
        self.serve(w1={"CheckpointLoaderSimple": checkpoint_info("flux.safetensors", "sdxl.safetensors")},
                   w2={"CheckpointLoaderSimple": checkpoint_info("sdxl.safetensors")})
        usable, skipped = await self.run_preflight()
        self.assertEqual([w["id"] for w in usable], ["w1"])
        self.assertEqual(list(skipped), ["w2"])
        self.assertEqual(skipped["w2"], [{"class_type": "CheckpointLoaderSimple", "node_id": "1",
                                          "input": "ckpt_name", "value": "flux.safetensors"}])
        # The log line reads as it did when the problems were strings.
        self.assertIn("[Distributed] Skipping worker w2: CheckpointLoaderSimple #1: "
                      "'flux.safetensors' is not an available ckpt_name", self.pf.logs)

    async def test_skipped_worker_gets_a_notice_listing_every_model(self):
        class Loader:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"ckpt_name": (["flux.safetensors", "both.safetensors"],)}}

        listed = {"checkpoints": ["flux.safetensors", "both.safetensors"], "diffusion_models": ["both.safetensors"],
                  "custom_nodes": ["flux.safetensors"]}
        folder_paths = types.ModuleType("folder_paths")
        folder_paths.folder_names_and_paths = listed
        threads = []

        def get_filename_list(category):
            threads.append(threading.get_ident())
            return listed[category]

        folder_paths.get_filename_list = get_filename_list
        master = types.ModuleType("nodes")
        master.NODE_CLASS_MAPPINGS = {"CheckpointLoaderSimple": Loader}
        prompt = {str(number): {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": name}}
                  for number, name in enumerate(["flux.safetensors", "both.safetensors", "gone.safetensors"], 1)}
        info = checkpoint_info("other.safetensors")
        self.serve(w1={"CheckpointLoaderSimple": checkpoint_info(
            "flux.safetensors", "both.safetensors", "gone.safetensors")}, w2={"CheckpointLoaderSimple": info})
        notices = self.pf.run_notices
        notices.reset()
        run = notices.Run()
        notices.begin(run, self.workers)

        with mock.patch.dict(sys.modules, {"nodes": master, "folder_paths": folder_paths}):
            await self.pf.preflight_workers(self.workers, lambda worker: prompt, "skip", notice_run=run)

        notice = notices.snapshot()["w2"]
        self.assertEqual((notice["code"], notice["level"], notice["message"], notice["models_total"]),
                         ("missing_models", "skipped", "missing model flux.safetensors (and 2 more)", 3))
        self.assertEqual([(m["value"], m["folder"], m["on_master"]) for m in notice["models"]], [
            ("flux.safetensors", "checkpoints", True),
            ("both.safetensors", None, True),       # two folders hold it: do not guess
            ("gone.safetensors", None, False),
        ])
        self.assertNotIn(threading.get_ident(), threads)  # scanned off the event loop
        self.assertEqual([entry["id"] for entry in notices.skipped(run)], ["w2"])

    async def test_fail_policy_records_the_notice_before_it_raises(self):
        self.serve(w1={"CheckpointLoaderSimple": checkpoint_info("flux.safetensors")},
                   w2={"CheckpointLoaderSimple": checkpoint_info("other.safetensors")})
        self.pf.run_notices.reset()
        with self.assertRaises(ValueError):
            await self.run_preflight("fail")
        self.assertEqual(self.pf.run_notices.snapshot()["w2"]["level"], "failed")

    async def test_a_missing_option_is_not_called_a_model(self):
        info = {"input": {"required": {"sampler_name": [["euler"]]}}}
        self.serve(w1={"KSampler": info}, w2={"KSampler": info})
        prompt = {"3": {"class_type": "KSampler", "inputs": {"sampler_name": "res_multistep"}}}
        self.pf.run_notices.reset()
        await self.run_preflight(prompt=prompt)
        self.assertEqual(self.pf.run_notices.snapshot()["w1"]["message"],
                         "does not offer 'res_multistep' for sampler_name")

    async def test_fail_policy_refuses_the_run_naming_worker_and_model(self):
        self.serve(w1={"CheckpointLoaderSimple": checkpoint_info("flux.safetensors")},
                   w2={"CheckpointLoaderSimple": checkpoint_info("other.safetensors")})
        with self.assertRaisesRegex(ValueError, r"worker w2: CheckpointLoaderSimple #1: 'flux.safetensors'"):
            await self.run_preflight("fail")

    async def test_off_policy_makes_no_requests(self):
        session = self.serve()
        usable, skipped = await self.run_preflight("off")
        self.assertEqual((usable, skipped, session.requests), (self.workers, {}, []))

    async def test_unknown_is_never_treated_as_missing(self):
        # w1 does not know the node class at all (404); w2 reports no options for the input.
        self.serve(w2={"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [[]]}}}})
        usable, skipped = await self.run_preflight()
        self.assertEqual(([w["id"] for w in usable], skipped), (["w1", "w2"], {}))

    async def test_a_worker_without_any_checkpoint_is_skipped(self):
        class Loader:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"ckpt_name": (["flux.safetensors"],)}}

        master = types.ModuleType("nodes")
        master.NODE_CLASS_MAPPINGS = {"CheckpointLoaderSimple": Loader}  # the master has the model
        self.serve(w1={"CheckpointLoaderSimple": checkpoint_info("flux.safetensors")},
                   w2={"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [[]]}}}})
        with mock.patch.dict(sys.modules, {"nodes": master}):
            usable, skipped = await self.run_preflight()
        self.assertEqual(([w["id"] for w in usable], list(skipped)), (["w1"], ["w2"]))

    async def _run_with_master_class(self, node_class, **extra_modules):
        master = types.ModuleType("nodes")
        master.NODE_CLASS_MAPPINGS = {"SelectDevice": node_class}
        info = {"input": {"required": {"device": [["default", "gpu:0"]]}}}
        self.serve(w1={"SelectDevice": info}, w2={"SelectDevice": info})
        prompt = {"1": {"class_type": "SelectDevice", "inputs": {"device": "gpu:1"}}}
        with mock.patch.dict(sys.modules, {"nodes": master, **extra_modules}):
            return await self.run_preflight(prompt=prompt)

    async def test_inputs_the_node_validates_itself_are_not_checked(self):
        # ComfyUI skips its own list check for these, so the worker would accept the value.
        class Named:
            @classmethod
            def VALIDATE_INPUTS(cls, device):
                return True

        class AnyInput:
            @classmethod
            def VALIDATE_INPUTS(cls, **kwargs):
                return True

        for node_class in (Named, AnyInput):
            with self.subTest(node_class.__name__):
                usable, skipped = await self._run_with_master_class(node_class)
                self.assertEqual(([w["id"] for w in usable], skipped), (["w1", "w2"], {}))

    async def test_other_inputs_of_a_node_with_its_own_validation_are_still_checked(self):
        class OtherInput:
            @classmethod
            def VALIDATE_INPUTS(cls, strength):
                return True

        usable, _ = await self._run_with_master_class(OtherInput)
        self.assertEqual(usable, [])

    async def test_new_style_node_counts_only_when_it_overrides_the_validator(self):
        class Base:
            @classmethod
            def GET_SCHEMA(cls):
                return None

            @classmethod
            def validate_inputs(cls, **kwargs):
                raise NotImplementedError

        class Overridden(Base):
            @classmethod
            def validate_inputs(cls, device):
                return True

        internal = types.ModuleType("comfy_api.internal")
        internal.first_real_override = lambda cls, name: getattr(cls, name) if name in cls.__dict__ else None
        fakes = {"comfy_api": types.ModuleType("comfy_api"), "comfy_api.internal": internal}
        usable, _ = await self._run_with_master_class(Overridden, **fakes)
        self.assertEqual([w["id"] for w in usable], ["w1", "w2"])

        class Plain(Base):
            pass

        usable, _ = await self._run_with_master_class(Plain, **fakes)
        self.assertEqual(usable, [])

    async def test_media_inputs_links_and_numbers_are_not_checked(self):
        session = self.serve(w1={"LoadImage": {"input": {"required": {"image": [["a.png"]]}}},
                                 "KSampler": {"input": {"required": {"seed": ["INT", {}]}}}},
                             w2={})
        await self.run_preflight()
        requested = {cls for _, cls in session.requests}
        self.assertEqual(requested, {"CheckpointLoaderSimple"})  # LoadImage/KSampler have nothing to compare

    async def test_path_separators_do_not_make_a_model_look_missing(self):
        prompt = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sub/flux.safetensors"}}}
        windows = checkpoint_info("sub\\flux.safetensors")
        self.serve(w1={"CheckpointLoaderSimple": windows}, w2={"CheckpointLoaderSimple": windows})
        usable, skipped = await self.run_preflight(prompt=prompt)
        self.assertEqual(([w["id"] for w in usable], skipped), (["w1", "w2"], {}))

    async def test_new_style_combo_spec_is_understood(self):
        info = {"input": {"required": {"ckpt_name": ["COMBO", {"options": ["a.safetensors"]}]}}}
        self.serve(w1={"CheckpointLoaderSimple": info}, w2={"CheckpointLoaderSimple": info})
        usable, skipped = await self.run_preflight()
        self.assertEqual(usable, [])
        self.assertEqual(sorted(skipped), ["w1", "w2"])

    async def test_object_info_is_cached_briefly_per_worker_and_class(self):
        session = self.serve(w1={"CheckpointLoaderSimple": checkpoint_info("flux.safetensors")},
                             w2={"CheckpointLoaderSimple": checkpoint_info("flux.safetensors")})
        await self.run_preflight()
        await self.run_preflight()
        self.assertEqual(len(session.requests), 2)  # one per worker, second run served from cache

    async def test_forget_asks_again_and_keeps_no_answer_from_before_it(self):
        session = self.serve(w1={}, w2={})
        await self.run_preflight()
        self.pf.forget()  # a file was sent
        original = session.get

        def get(url, **options):  # the file arrives while this question is on its way
            self.pf.forget()
            return original(url, **options)

        session.get = get
        await self.run_preflight()
        self.assertEqual(len(session.requests), 4)
        session.get = original
        await self.run_preflight()
        self.assertEqual(len(session.requests), 6)

    async def test_serverless_pools_and_prompt_build_errors_are_not_checked(self):
        self.serve()
        self.workers = [{"id": "pool", "type": "serverless"}, {"id": "w1"}]

        def build(worker):
            raise RuntimeError("cannot build")

        usable, skipped = await self.pf.preflight_workers(self.workers, build, "skip")
        self.assertEqual(([w["id"] for w in usable], skipped), (["pool", "w1"], {}))

    def test_policy_defaults_to_skip_and_rejects_garbage(self):
        self.assertEqual(self.pf.resolve_policy({}), "skip")
        self.assertEqual(self.pf.resolve_policy({"model_preflight": "fail"}), "fail")
        self.assertEqual(self.pf.resolve_policy({"model_preflight": "bogus"}), "skip")
        self.assertEqual(self.pf.resolve_policy(None), "skip")


if __name__ == "__main__":
    unittest.main()
