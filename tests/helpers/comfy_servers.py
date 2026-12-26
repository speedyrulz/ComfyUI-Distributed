"""Start a real master and real workers (ComfyUI on the CPU) for end-to-end tests.

    with comfy_cluster(source_root, count=2) as cluster:
        entry = cluster.master.run(seed_prompt(5), cluster.worker_ids)
        cluster.master.read_images(entry, SAVE_NODE)

Every server gets its own temporary base directory (with a copy of this
extension and its own gpu_config.json) and an in-memory database. Server 0 is
the master; the others are saved in its config as enabled remote workers with
ids "w1", "w2", ... Standard library only; images are read with Pillow.
"""
import contextlib
import io
import json
import os
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
READY_TIMEOUT = 120.0
RUN_TIMEOUT = 60.0
POLL = 0.1
SAVE_NODE = "4"

# Not part of the extension as ComfyUI loads it, or written by a running one.
_NOT_COPIED = {".git", "node_modules", "tests", "__pycache__", ".pytest_cache", "logs", "bin", ".venv", "venv"}

# Test-only nodes. The image is flat gray holding seed % 256, so a test can read
# back which seed made it; sleep_seconds keeps a run busy and honours interrupts,
# and ends early once a file named by "gate" is in the input folder (open_gate);
# until then "<gate>.waiting" says that it is there (at_gate). "{seed}" in a gate
# stands for the seed. "after" only gives the node something to wait for.
# DistTestUpscaleInputs lets the real Ultimate SD Upscale Distributed run without
# models: only its sampling of a tile is replaced, by the unchanged tile.
# DistTestTinyModel is a real, tiny and random model for real samplers. Each step sleeps,
# three times as long with a file "slow" in the input folder. Before step number "hold_at"
# (from 0, over all samplers and tiles) it waits for its gate, and an upscale on the master
# waits for "<gate>-end" when every tile is done.
_TEST_NODES = '''
import os
import sys
import time

import torch
import comfy.model_management
import folder_paths
import nodes


class DistTestModel:
    """Names a checkpoint file without loading it."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "ckpt_name": (folder_paths.get_filename_list("checkpoints"),)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "passthrough"
    CATEGORY = "testing"

    def passthrough(self, images, ckpt_name):
        return (images,)


class DistTestImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 62}),
            "sleep_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 600.0}),
        }, "optional": {"gate": ("STRING", {"default": ""}), "after": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "make"
    CATEGORY = "testing"

    def make(self, seed, sleep_seconds, gate="", after=None):
        end = time.monotonic() + sleep_seconds
        gate = gate and os.path.join(folder_paths.get_input_directory(), gate.replace("{seed}", str(seed)))
        if gate and not os.path.exists(gate):
            open(gate + ".waiting", "w").close()
        while time.monotonic() < end and not (gate and os.path.exists(gate)):
            comfy.model_management.throw_exception_if_processing_interrupted()
            time.sleep(0.05)
        # +0.25 survives both truncation and rounding to 8 bits.
        return (torch.full((1, 16, 16, 3), (seed % 256 + 0.25) / 255.0),)


class DistTestUpscaleInputs:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("MODEL", "CONDITIONING", "VAE")
    FUNCTION = "make"
    CATEGORY = "testing"

    def make(self):
        upscale = nodes.NODE_CLASS_MAPPINGS["UltimateSDUpscaleDistributed"]
        runtime = sys.modules[upscale.__module__]._UpscaleRuntime
        runtime.process_tiles_batch = lambda self, tile_batch, *args: tile_batch
        return ("no model", [], "no vae")


def _wait_at(gate):
    gate = os.path.join(folder_paths.get_input_directory(), gate)
    if not os.path.exists(gate):
        open(gate + ".waiting", "w").close()
    end = time.monotonic() + 60
    while time.monotonic() < end and not os.path.exists(gate):
        comfy.model_management.throw_exception_if_processing_interrupted()
        time.sleep(0.05)


class TinyVAE:
    def encode(self, image):
        image = image[..., :1].movedim(-1, 1).expand(-1, 4, -1, -1)
        return torch.nn.functional.interpolate(image, scale_factor=0.125)

    def decode(self, latent):
        return torch.nn.functional.interpolate(latent[:, :3], scale_factor=8.0).movedim(1, -1).clamp(0, 1)

    def spacial_compression_encode(self):
        return 8


class DistTestTinyModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "step_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 60.0, "step": 0.001}),
            "gate": ("STRING", {"default": ""}),
            "hold_at": ("INT", {"default": 0}),
        }}

    RETURN_TYPES = ("MODEL", "CONDITIONING", "VAE")
    FUNCTION = "make"
    CATEGORY = "testing"

    def make(self, step_seconds, gate, hold_at):
        import comfy.model_patcher
        import comfy.supported_models

        config = comfy.supported_models.SD15(dict(
            image_size=32, in_channels=4, out_channels=4, model_channels=32, num_res_blocks=1, channel_mult=(1,),
            transformer_depth=[0], transformer_depth_output=[0, 0], transformer_depth_middle=0, context_dim=768,
            num_heads=8, use_spatial_transformer=True, legacy=False))
        config.set_inference_dtype(torch.float32, None)
        cpu = torch.device("cpu")
        model = config.get_model({}, device=cpu)
        with torch.no_grad():
            for weights in model.parameters():
                weights.normal_(0.0, 0.01)
        patcher = comfy.model_patcher.ModelPatcher(model, load_device=cpu, offload_device=cpu)
        slow = os.path.exists(os.path.join(folder_paths.get_input_directory(), "slow"))
        steps = 0

        def step(apply, args):
            nonlocal steps
            if steps == hold_at:
                _wait_at(gate)
            steps += 1
            time.sleep(step_seconds * (3 if slow else 1))
            return apply(args["input"], args["timestep"], **args["c"])

        patcher.set_model_unet_function_wrapper(step)

        upscale = nodes.NODE_CLASS_MAPPINGS["UltimateSDUpscaleDistributed"]
        runtime = sys.modules[upscale.__module__]._UpscaleRuntime
        if "process_tiles_batch" in vars(runtime):
            del runtime.process_tiles_batch  # DistTestUpscaleInputs replaced the sampling
        if not hasattr(DistTestTinyModel, "cleanup"):
            DistTestTinyModel.cleanup = runtime._cleanup_static_job

        def cleanup(self, job_id):
            try:
                _wait_at(gate + "-end")
            finally:
                DistTestTinyModel.cleanup(self, job_id)

        runtime._cleanup_static_job = cleanup
        return (patcher, [[torch.zeros(1, 4, 768), {}]], TinyVAE())


NODE_CLASS_MAPPINGS = {"DistTestImage": DistTestImage, "DistTestModel": DistTestModel,
                       "DistTestUpscaleInputs": DistTestUpscaleInputs, "DistTestTinyModel": DistTestTinyModel}
'''

# Requests stay on this machine whatever proxy the environment names.
_http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def seed_prompt(seed, sleep_seconds=0.0, gate="", load_balance=False):
    """DistributedSeed -> DistTestImage -> DistributedCollector -> SaveImage."""
    return {
        "1": {"class_type": "DistributedSeed", "inputs": {"seed": seed}},
        "2": {"class_type": "DistTestImage", "inputs": {"seed": ["1", 0], "sleep_seconds": sleep_seconds,
                                                         "gate": gate}},
        "3": {"class_type": "DistributedCollector", "inputs": {"images": ["2", 0], "load_balance": load_balance}},
        SAVE_NODE: {"class_type": "SaveImage", "inputs": {"images": ["3", 0], "filename_prefix": "dist_test"}},
    }


def local_prompt(seed, sleep_seconds=0.0, gate=""):
    """DistTestImage -> SaveImage: nothing distributed."""
    return {
        "2": {"class_type": "DistTestImage", "inputs": {"seed": seed, "sleep_seconds": sleep_seconds, "gate": gate}},
        SAVE_NODE: {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "dist_test"}},
    }


def image_list_prompt(count, sleep_seconds=0.0, gate=""):
    """An image list whose items are DistTestImages with the seeds 0, 1, ... -> SaveImage."""
    return {
        "1": {"class_type": "EmptyImage", "inputs": {"width": 16, "height": 16, "batch_size": count, "color": 0}},
        "2": {"class_type": "DistributedImageListStart", "inputs": {"images": ["1", 0]}},
        "3": {"class_type": "DistTestImage", "inputs": {"seed": ["2", 2], "sleep_seconds": sleep_seconds,
                                                         "gate": gate, "after": ["2", 0]}},
        "5": {"class_type": "DistributedImageListEnd", "inputs": {"images": ["3", 0], "context": ["2", 3]}},
        SAVE_NODE: {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "dist_test"}},
    }


def upscale_prompt(seed):
    """DistTestImage -> UltimateSDUpscaleDistributed (real, except for the sampling) -> SaveImage."""
    prompt = local_prompt(seed)
    prompt["5"] = {"class_type": "DistTestUpscaleInputs", "inputs": {}}
    prompt["3"] = {"class_type": "UltimateSDUpscaleDistributed", "inputs": {
        "upscaled_image": ["2", 0], "model": ["5", 0], "positive": ["5", 1], "negative": ["5", 1], "vae": ["5", 2],
        "seed": seed, "steps": 1, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 0.5,
        "tile_width": 64, "tile_height": 64, "padding": 8, "mask_blur": 0, "force_uniform_tiles": True,
        "tiled_decode": False}}
    prompt[SAVE_NODE]["inputs"]["images"] = ["3", 0]
    return prompt


def _tiny_model(gate, hold_at, step_seconds):
    return {"class_type": "DistTestTinyModel",
            "inputs": {"step_seconds": step_seconds, "gate": gate, "hold_at": hold_at}}


def two_samplers_prompt(steps, gate, hold_at, step_seconds=0.0):
    """KSampler -> KSampler (Advanced) -> VAEDecode -> DistributedCollector -> SaveImage, with real samplers."""
    common = {"model": ["1", 0], "positive": ["1", 1], "negative": ["1", 1], "cfg": 1.0,
              "sampler_name": "euler", "scheduler": "simple"}
    return {
        "1": _tiny_model(gate, hold_at, step_seconds),
        "2": {"class_type": "EmptyLatentImage", "inputs": {"width": 64, "height": 64, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {
            **common, "latent_image": ["2", 0], "seed": 1, "steps": steps[0], "denoise": 1.0}},
        "6": {"class_type": "KSamplerAdvanced", "inputs": {
            **common, "latent_image": ["5", 0], "add_noise": "enable", "noise_seed": 1, "steps": steps[1],
            "start_at_step": 0, "end_at_step": 10000, "return_with_leftover_noise": "disable"}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "3": {"class_type": "DistributedCollector", "inputs": {"images": ["7", 0], "load_balance": False}},
        SAVE_NODE: {"class_type": "SaveImage", "inputs": {"images": ["3", 0], "filename_prefix": "dist_test"}},
    }


def sampled_upscale_prompt(size, steps, gate, hold_at, step_seconds=0.0):
    """A size x size upscale in 64 px tiles that are really sampled -> SaveImage."""
    prompt = upscale_prompt(1)
    prompt["2"] = {"class_type": "EmptyImage", "inputs": {"width": size, "height": size, "batch_size": 1, "color": 0}}
    prompt["5"] = _tiny_model(gate, hold_at, step_seconds)
    prompt["3"]["inputs"].update(steps=steps, denoise=1.0)
    return prompt


class SpoiledAnswers:
    """A proxy on ``port`` in front of a server. The answer to the next POST /prompt can be spoiled, once.

    The server itself does get that prompt and accepts it. ``spoil`` is an HTTP
    status to answer instead, or a function to call before the connection is
    closed without an answer.
    """

    def __init__(self, server):
        self.spoil = None
        self._target = ("127.0.0.1", server.port)
        self._tcp = socketserver.ThreadingTCPServer(("127.0.0.1", 0), self._serve)
        self._tcp.daemon_threads = True  # close() does not wait for open connections
        self.port = self._tcp.server_address[1]
        threading.Thread(target=self._tcp.serve_forever, daemon=True).start()

    def _serve(self, client, *_):
        try:
            server = socket.create_connection(self._target, timeout=10)
        except OSError:
            return  # the server is gone: no answer either
        server.settimeout(None)
        spoil = None

        def answers():
            while data := server.recv(65536):
                if spoil is None:
                    client.sendall(data)
                    continue
                assert data.startswith(b"HTTP/1.1 200"), data
                if callable(spoil):
                    spoil()
                else:
                    client.sendall(f"HTTP/1.1 {spoil} Spoiled\r\nContent-Length: 0\r\n\r\n".encode())
                return

        def end_after(copy):
            try:
                with contextlib.suppress(OSError):
                    copy()
            finally:
                for side in (client, server):
                    with contextlib.suppress(OSError):
                        side.shutdown(socket.SHUT_RDWR)

        def requests():
            nonlocal spoil
            while data := client.recv(65536):
                if data.startswith(b"POST /prompt ") and self.spoil is not None:
                    spoil, self.spoil = self.spoil, None
                server.sendall(data)

        back = threading.Thread(target=end_after, args=(answers,), daemon=True)
        back.start()
        end_after(requests)
        back.join()
        server.close()

    def close(self):
        self._tcp.shutdown()
        self._tcp.server_close()


def _free_ports(count):
    sockets = [socket.socket() for _ in range(count)]
    try:
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


class ComfyServer:
    def __init__(self, name, source_root, base, port, extra_args=(), env=None):
        self.name = name
        self.source_root = Path(source_root).resolve()
        self.base = Path(base)
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.extra_args = list(extra_args)
        self.env = dict(env or {})  # read at every start
        self.extension_dir = self.base / "custom_nodes" / "ComfyUI-Distributed"
        self.log_path = self.base / "server.log"
        self.process = None

    def prepare(self, config):
        for name in ("custom_nodes", "input", "output", "temp", "user", "front_end"):
            (self.base / name).mkdir(parents=True, exist_ok=True)

        def ignore(directory, names):
            # CI checks ComfyUI out inside the repository: never copy it.
            return [name for name in names
                    if name in _NOT_COPIED or name.startswith("gpu_config.json")
                    or self.source_root == (Path(directory) / name).resolve()]

        shutil.copytree(ROOT, self.extension_dir, ignore=ignore)
        (self.extension_dir / "gpu_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        nodes = self.base / "custom_nodes" / "dist_test_nodes"
        nodes.mkdir()
        (nodes / "__init__.py").write_text(_TEST_NODES, encoding="utf-8")

    def start(self):
        env = {key: value for key, value in os.environ.items()
               if not key.upper().startswith(("COMFYUI_", "RUNPOD_"))
               and key.upper() not in ("PYTHONPATH", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")}
        env.update(
            PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
            # "-1", because an empty value does not hide the GPUs on Windows.
            CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="",
            HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1", NO_PROXY="*",
            # Small tensors: more threads only slow down a busy machine.
            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        )
        env.update(self.env)
        command = [
            sys.executable, str(self.source_root / "main.py"), "--cpu",
            "--listen", "127.0.0.1", "--port", str(self.port),
            "--base-directory", str(self.base),
            "--front-end-root", str(self.base / "front_end"),
            "--database-url", "sqlite:///:memory:",
            "--disable-auto-launch", "--disable-api-nodes",
            *self.extra_args,
        ]
        with open(self.log_path, "ab") as log_file:  # the child keeps its own handle
            self.process = subprocess.Popen(command, cwd=self.base, env=env, stdin=subprocess.DEVNULL,
                                            stdout=log_file, stderr=subprocess.STDOUT)

    def log_tail(self, lines=60):
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        state = "not started" if self.process is None else f"exit code {self.process.poll()}"
        return f"----- {self.name} (port {self.port}, {state}) -----\n" + "\n".join(text.splitlines()[-lines:])

    def request(self, path, body=None, timeout=30.0):
        """GET, or POST when a body is given. Returns the raw response bytes."""
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(f"{self.url}/api{path}", data=data, headers={"Content-Type": "application/json"})
        try:
            with _http.open(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise AssertionError(f"{path} on {self.name}: HTTP {exc.code}: {detail}\n{self.log_tail()}") from None

    def json(self, path, body=None, timeout=30.0):
        return json.loads(self.request(path, body, timeout))

    def wait_ready(self, timeout=READY_TIMEOUT):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise AssertionError(f"{self.name} stopped while starting\n{self.log_tail()}")
            try:
                # Both our nodes and the test pack must have loaded.
                loaded = (self.json("/object_info/DistributedCollector", timeout=5)
                          and self.json("/object_info/DistTestImage", timeout=5))
            except OSError:
                pass  # not listening yet
            else:
                if not loaded:
                    raise AssertionError(f"{self.name} is up without the test nodes\n{self.log_tail()}")
                return
            time.sleep(POLL)
        raise AssertionError(f"{self.name} not ready after {timeout}s\n{self.log_tail()}")

    def queue(self, prompt, worker_ids=(), **fields):
        """Queue through POST /distributed/queue and return the prompt id."""
        body = {"prompt": prompt, "client_id": uuid.uuid4().hex, "enabled_worker_ids": list(worker_ids), **fields}
        return self.json("/distributed/queue", body, timeout=RUN_TIMEOUT)["prompt_id"]

    def open_gate(self, name):
        """Let every DistTestImage on this server that waits for ``name`` go on."""
        (self.base / "input" / name).touch()

    def at_gate(self, name):
        """A DistTestImage here has reached the gate since the last close_gate."""
        return (self.base / "input" / f"{name}.waiting").exists()

    def close_gate(self, name):
        """Make the next DistTestImage on this server wait for ``name`` again."""
        for file in (name, f"{name}.waiting"):
            (self.base / "input" / file).unlink()

    def queued_ids(self, state):
        """Prompt ids "running" or "pending" here, in the order they (will) run."""
        return [item[1] for item in sorted(self.json("/queue")[f"queue_{state}"], key=lambda item: item[:2])]

    def finished_seeds(self):
        """The first seed in every finished prompt, oldest first."""
        found = []
        for entry in self.json("/history").values():
            graph = entry["prompt"][2]
            found.append(next(node["inputs"]["seed"] for node_id, node in sorted(graph.items())
                              if isinstance(node["inputs"].get("seed"), int)))
        return found

    def wait_history(self, prompt_id, timeout=RUN_TIMEOUT, check=True):
        """Wait for the history entry; with ``check`` it must also have succeeded."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise AssertionError(f"{self.name} stopped during a run\n{self.log_tail()}")
            entry = self.json(f"/history/{prompt_id}").get(prompt_id)
            if entry:
                status = entry.get("status") or {}
                if check and status.get("status_str") != "success":
                    raise AssertionError(f"Run failed on {self.name}: {status}\n{self.log_tail()}")
                return entry
            time.sleep(POLL)
        raise AssertionError(f"No history for {prompt_id} on {self.name} after {timeout}s\n{self.log_tail()}")

    def run(self, prompt, worker_ids=(), timeout=RUN_TIMEOUT, **fields):
        return self.wait_history(self.queue(prompt, worker_ids, **fields), timeout)

    def read_images(self, entry, node_id=SAVE_NODE):
        """The node's saved images, in order, as PIL images fetched through /view."""
        from PIL import Image

        images = []
        for ref in entry["outputs"][node_id]["images"]:
            query = urllib.parse.urlencode({key: ref[key] for key in ("filename", "subfolder", "type")})
            images.append(Image.open(io.BytesIO(self.request(f"/view?{query}"))).convert("RGB"))
        return images

    def read_seeds(self, entry, node_id=SAVE_NODE):
        """seed % 256 of each DistTestImage result, in output order."""
        return [image.getpixel((0, 0))[0] for image in self.read_images(entry, node_id)]

    def kill(self):
        """End the process at once (SIGKILL; TerminateProcess on Windows)."""
        if self.process is not None:
            self.process.kill()
            self.process.wait(timeout=30)

    def stop(self):
        if self.process is None or self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.kill()


class ComfyCluster:
    def __init__(self, servers):
        self.servers = servers
        self.master = servers[0]
        self.workers = servers[1:]
        self.worker_ids = [f"w{index}" for index in range(1, len(servers))]

    def logs(self, lines=60):
        return "\n".join(server.log_tail(lines) for server in self.servers)

    def stop(self):
        for server in self.servers:
            server.stop()


@contextlib.contextmanager
def comfy_cluster(source_root, count=2, extra_args=None, settings=None, prepared=None, env=None):
    """Run ``count`` ComfyUI servers.

    ``extra_args`` maps a server index to extra command-line arguments, and
    ``env`` to environment variables (the test's own COMFYUI_* are not passed on);
    ``settings`` adds to the master's gpu_config.json settings; ``prepared`` is
    called with each server before it starts, when its files are in place.
    """
    extra_args, env = extra_args or {}, env or {}
    # A process that is still closing must not turn a result into a cleanup error on Windows.
    keep_errors = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}
    with tempfile.TemporaryDirectory(prefix="dist-servers-", **keep_errors) as root:
        ports = _free_ports(count)
        cluster = ComfyCluster([
            ComfyServer("master" if index == 0 else f"worker w{index}", source_root,
                        Path(root) / f"server{index}", port, extra_args.get(index, ()), env.get(index))
            for index, port in enumerate(ports)
        ])
        workers = [{"id": worker_id, "name": worker_id, "type": "remote", "host": "127.0.0.1",
                    "port": server.port, "enabled": True}
                   for worker_id, server in zip(cluster.worker_ids, cluster.workers)]
        try:
            for index, server in enumerate(cluster.servers):
                server.prepare({"master": {"host": ""}, "workers": workers if index == 0 else [],
                                "settings": {"debug": True, **((settings or {}) if index == 0 else {})}})
                if prepared:
                    prepared(server)
                server.start()
            for server in cluster.servers:
                server.wait_ready()
            yield cluster
        except BaseException:
            print(cluster.logs())  # pytest shows it with the failure
            raise
        finally:
            cluster.stop()
