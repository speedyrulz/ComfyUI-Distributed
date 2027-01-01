import contextlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.engine import URL, make_url


def _load_process_module(module_filename: str):
    module_path = Path(__file__).resolve().parents[1] / "workers" / "process" / module_filename
    package_name = "dist_proc_testpkg"
    module_name = module_filename[:-3]

    for mod_name in list(sys.modules):
        if mod_name == package_name or mod_name.startswith(f"{package_name}."):
            del sys.modules[mod_name]

    root_pkg = types.ModuleType(package_name)
    root_pkg.__path__ = []
    sys.modules[package_name] = root_pkg

    workers_pkg = types.ModuleType(f"{package_name}.workers")
    workers_pkg.__path__ = [str(module_path.parents[1])]
    sys.modules[f"{package_name}.workers"] = workers_pkg

    process_pkg = types.ModuleType(f"{package_name}.workers.process")
    process_pkg.__path__ = []
    sys.modules[f"{package_name}.workers.process"] = process_pkg

    utils_pkg = types.ModuleType(f"{package_name}.utils")
    utils_pkg.__path__ = [str(module_path.parents[2] / "utils")]  # for modules without a stand-in below
    sys.modules[f"{package_name}.utils"] = utils_pkg

    logging_module = types.ModuleType(f"{package_name}.utils.logging")
    logging_module.debug_log = lambda *_args, **_kwargs: None
    logging_module.log = lambda *_args, **_kwargs: None
    sys.modules[f"{package_name}.utils.logging"] = logging_module

    process_module = types.ModuleType(f"{package_name}.utils.process")
    process_module.get_process_start_id = lambda _pid: None
    process_module.get_python_executable = lambda: "/usr/bin/test-python"
    process_module.is_process_alive = lambda _pid: False
    process_module.terminate_process = lambda *_args, **_kwargs: None
    process_module.get_process_create_time = lambda _pid: None
    process_module.create_times_match = lambda actual, expected: actual == expected
    process_module.open_verified_process = lambda *_args, **_kwargs: None
    sys.modules[f"{package_name}.utils.process"] = process_module

    config_module = types.ModuleType(f"{package_name}.utils.config")
    config_module.load_config = lambda: {"workers": [], "settings": {"stop_workers_on_master_exit": False}}
    config_module.save_config = lambda _config: None
    config_module.config_update = lambda mutate: (mutate(config_module.load_config()), True)[1]
    sys.modules[f"{package_name}.utils.config"] = config_module
    constants_module = types.ModuleType(f"{package_name}.utils.constants")
    constants_module.PROCESS_TERMINATION_TIMEOUT = 1
    constants_module.PROCESS_WAIT_TIMEOUT = 1
    constants_module.WORKER_CHECK_INTERVAL = 0.01
    sys.modules[f"{package_name}.utils.constants"] = constants_module
    network_module = types.ModuleType(f"{package_name}.utils.network")
    network_module.get_server_port = lambda: 8189
    network_module.get_server_host = lambda: "127.0.0.1"
    sys.modules[f"{package_name}.utils.network"] = network_module

    spec = importlib.util.spec_from_file_location(
        f"{package_name}.workers.process.{module_name}",
        module_path,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


root_discovery_module = _load_process_module("root_discovery.py")
launch_builder_module = _load_process_module("launch_builder.py")


class ComfyRootDiscoveryTests(unittest.TestCase):
    # Absolute on every OS (a drive letter on Windows), so abspath leaves them alone.
    OPT_ROOT = os.path.abspath(os.path.join(os.sep, "opt", "ComfyUI"))
    SRV_ROOT = os.path.abspath(os.path.join(os.sep, "srv", "ComfyUI"))

    def test_prefers_loaded_comfyui_module_path(self):
        discovery = root_discovery_module.ComfyRootDiscovery()
        server_module = types.SimpleNamespace(__file__=os.path.join(self.OPT_ROOT, "server.py"))

        def fake_exists(path):
            return path == os.path.join(self.OPT_ROOT, "main.py")

        with patch.dict(sys.modules, {"server": server_module}, clear=False), \
             patch.object(root_discovery_module.os.path, "exists", side_effect=fake_exists), \
             patch.dict(root_discovery_module.os.environ, {}, clear=True):
            self.assertEqual(discovery.find_comfy_root(), self.OPT_ROOT)

    def _find_without_runtime_hints(self, exists):
        discovery = root_discovery_module.ComfyRootDiscovery()
        module_file = os.path.join(self.SRV_ROOT, "custom_nodes", "ComfyUI-Distributed",
                                   "workers", "process", "root_discovery.py")
        no_modules = {"server": None, "folder_paths": None, "main": None}
        with patch.dict(sys.modules, no_modules, clear=False), \
             patch.object(root_discovery_module, "__file__", module_file), \
             patch.object(root_discovery_module.os.path, "exists", side_effect=exists), \
             patch.dict(root_discovery_module.os.environ, {}, clear=True):
            return discovery.find_comfy_root()

    def test_custom_nodes_layout_finds_the_comfyui_folder_not_the_extension(self):
        checked = []

        def fake_exists(path):
            checked.append(path)
            return path == os.path.join(self.SRV_ROOT, "main.py")

        self.assertEqual(self._find_without_runtime_hints(fake_exists), self.SRV_ROOT)
        # Found by going up from custom_nodes, before the Docker paths are tried.
        self.assertNotIn("/basedir", checked)

    def test_last_resort_guess_is_the_comfyui_folder(self):
        self.assertEqual(self._find_without_runtime_hints(lambda path: False), self.SRV_ROOT)


# Prints what a real ComfyUI's argument parser makes of a command line.
_PARSE_ARGS = (
    "import json, sys; from comfy.cli_args import parser; "
    "print(json.dumps(vars(parser.parse_args(sys.argv[1:])), default=str))"
)


@contextlib.contextmanager
def _working_directory(path):
    # A real chdir: Windows' abspath asks the OS for the cwd, not os.getcwd().
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _database_path(url):
    # The path as ComfyUI reads it: SQLAlchemy 2.1 writes a drive colon as %3A.
    assert url.startswith("sqlite:///"), url
    return make_url(url).database


class LaunchCommandBuilderTests(unittest.TestCase):
    def build_command(self, root, worker=None, runtime=None):
        builder = launch_builder_module.LaunchCommandBuilder()
        worker = worker or {"id": "worker-a", "port": 8190}
        runtime = runtime if runtime is not None else Namespace(database_url=None)
        with patch.object(builder, "_get_runtime_args", return_value=runtime):
            return builder.build_launch_command(worker, str(root))

    def test_verbose_reaches_the_worker_as_a_console_level(self):
        cases = [
            ([], []),
            ([("DEBUG", None)], ["--verbose", "DEBUG"]),
            ([("DEBUG", "master.log")], []),
            ([("WARNING", None), ("DETAIL", "master.log")], ["--verbose", "WARNING"]),
            ("DEBUG", ["--verbose", "DEBUG"]),  # ComfyUI before 0.50 stores a string.
            ("INFO", []),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").touch()
            for verbose, expected in cases:
                with self.subTest(verbose=verbose):
                    cmd = self.build_command(root, runtime=Namespace(verbose=verbose))
                    start = cmd.index("--verbose") if "--verbose" in cmd else len(cmd)
                    self.assertEqual(cmd[start:start + len(expected)], expected)
                    self.assertEqual(cmd.count("--verbose"), 1 if expected else 0)

    @unittest.skipUnless(os.environ.get("COMFYUI_SOURCE_ROOT"), "Set COMFYUI_SOURCE_ROOT to parse with real ComfyUI")
    def test_real_comfyui_parser_accepts_the_worker_command(self):
        def parse(argv):
            result = subprocess.run(
                [sys.executable, "-c", _PARSE_ARGS, *argv],
                cwd=os.environ["COMFYUI_SOURCE_ROOT"], capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, f"{argv}: {result.stderr}")
            return json.loads(result.stdout.splitlines()[-1])

        masters = [[], ["--verbose"], ["--verbose", "DEBUG"]]
        if isinstance(parse([])["verbose"], list):  # ComfyUI 0.50 and later
            masters.append(["--verbose", "DEBUG", "--verbose", "DEBUG", "master.log"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").touch()
            for argv in masters:
                with self.subTest(argv=argv):
                    cmd = self.build_command(root, runtime=Namespace(**parse(argv)))
                    parse(cmd[2:])

    def test_normal_vram_uses_only_flags_supported_by_the_current_core(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").touch()
            for settings in ({"vram_mode": "normalvram", "disable_smart_memory": True},
                             {"extra_args": "--normalvram --disable-smart-memory"}):
                worker = {"id": "worker-a", "port": 8190, **settings}
                for supported in (False, True):
                    with self.subTest(settings=settings, supported=supported):
                        runtime = Namespace(normalvram=False) if supported else Namespace()
                        cmd = self.build_command(root, worker, runtime)
                        self.assertEqual(cmd.count("--normalvram"), int(supported))
                        self.assertEqual(cmd.count("--disable-smart-memory"), 1)
                        self.assertFalse(set(cmd) & {"--novram", "--lowvram", "--highvram"})

    def test_approvals_allow_only_the_closed_set_of_launch_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").touch()
            policy = root / "policy.json"
            policy.touch(mode=0o600)
            policy.write_text('{"version":1}')
            runtime = Namespace(listen="192.0.2.1")
            with patch.dict(os.environ, {"COMFYUI_DISTRIBUTED_POLICY": str(policy)}):
                for extra in ["--database-url sqlite:///explicit.db", "--disable-assets", "--user-directory=profiles",
                              "--base-directory data", "--port 8189", "--preview-method auto"]:
                    with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "launch settings"):
                        self.build_command(root, {"id": "worker-a", "port": 8190, "extra_args": extra})
                cmd = self.build_command(root, {"id": "worker-a", "port": 8190, "vram_mode": "lowvram"}, runtime)
                self.assertNotIn("--listen", cmd)
                self.assertIn("--lowvram", cmd)
            # Without a policy file the master's address is inherited and extra_args stay free-form.
            cmd = self.build_command(root, {"id": "worker-a", "port": 8190, "extra_args": "--preview-method auto"}, runtime)
            self.assertEqual(cmd[cmd.index("--listen") + 1], "192.0.2.1")
            self.assertIn("--preview-method", cmd)

    def test_extra_args_win_over_the_typed_settings(self):
        args = launch_builder_module.worker_launch_args
        typed = {"allow_lan": True, "vram_mode": "lowvram", "disable_smart_memory": True}
        self.assertEqual(args(typed), ["--listen", "0.0.0.0", "--lowvram", "--disable-smart-memory"])
        self.assertEqual(args({**typed, "extra_args": "--listen 192.0.2.1 --novram --disable-smart-memory"}),
                         ["--listen", "192.0.2.1", "--novram", "--disable-smart-memory"])

    def test_database_is_unique_and_stable_by_worker_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").touch()
            first = self.build_command(root, {"id": "worker-a", "port": 8190})
            renamed = self.build_command(root, {
                "id": "worker-a", "port": 9001, "name": "Renamed", "cuda_device": 3,
            })
            second = self.build_command(root, {"id": "worker-b", "port": 8191})
            database = first[first.index("--database-url") + 1]
            self.assertEqual(database, renamed[renamed.index("--database-url") + 1])
            self.assertNotEqual(database, second[second.index("--database-url") + 1])
            self.assertTrue(_database_path(database).startswith(root.as_posix() + "/"))
            self.assertTrue(Path(_database_path(database)).parent.is_dir())
            self.assertNotIn("--disable-assets", first)

    def test_database_uses_effective_user_or_base_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").touch()
            for extra_args, expected in [
                (f'--user-directory "{root / "custom user"}"', root / "custom user"),
                (f'--base-directory "{root / "custom base"}"', root / "custom base" / "user"),
            ]:
                with self.subTest(extra_args=extra_args):
                    cmd = self.build_command(root, {
                        "id": "worker-a", "port": 8190, "extra_args": extra_args,
                    })
                    database = cmd[cmd.index("--database-url") + 1]
                    self.assertTrue(_database_path(database).startswith(expected.as_posix() + "/"))
            cmd = self.build_command(root, runtime=Namespace(
                database_url="sqlite:///master.db", user_directory=str(root / "runtime user"),
            ))
            database = cmd[cmd.index("--database-url") + 1]
            self.assertTrue(_database_path(database).startswith((root / "runtime user").as_posix() + "/"))
            self.assertNotEqual(database, "sqlite:///master.db")

    def test_relative_database_directories_use_the_cwd_they_were_given_for(self):
        # Inherited paths belong to the master's cwd, extra_args to the worker's.
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory).resolve()  # the cwd is reported resolved
            root = directory / "ComfyUI"
            root.mkdir()
            (root / "main.py").touch()
            launcher = directory / "launcher"
            launcher.mkdir()
            cases = [
                (Namespace(database_url=None, user_directory="profiles"), "", launcher / "profiles"),
                (Namespace(database_url=None, base_directory="data"), "", launcher / "data/user"),
                (Namespace(database_url=None), "--user-directory=profiles", root / "profiles"),
                (Namespace(database_url=None), "--base-directory data", root / "data/user"),
            ]
            for runtime, extra, expected in cases:
                with self.subTest(runtime=runtime, extra=extra), _working_directory(launcher):
                    cmd = self.build_command(root, {
                        "id": "worker-a", "port": 8190, "extra_args": extra,
                    }, runtime)
                    database = make_url(cmd[cmd.index("--database-url") + 1]).database
                    self.assertEqual(Path(database).parent, expected / "distributed/workers")

    def test_inherited_relative_paths_are_resolved_in_the_masters_cwd(self):
        directories = ["base", "temp", "input", "output", "user", "models"]
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory).resolve()  # the cwd is reported resolved
            root = directory / "ComfyUI"
            root.mkdir()
            (root / "main.py").touch()
            launcher = directory / "launcher"
            launcher.mkdir()
            runtime = Namespace(
                front_end_root="web", extra_model_paths_config=[["a.yaml", "b.yaml"], ["c.yaml"]],
                **{f"{name}_directory": f"my_{name}" for name in directories},
            )
            with _working_directory(launcher):
                cmd = self.build_command(root, {
                    "id": "worker-a", "port": 8190, "extra_args": "--output-directory own",
                }, runtime)
        for name in directories:
            with self.subTest(name=name):
                self.assertEqual(cmd[cmd.index(f"--{name}-directory") + 1], str(launcher / f"my_{name}"))
        self.assertEqual(cmd[cmd.index("--front-end-root") + 1], str(launcher / "web"))
        for name in ["a.yaml", "b.yaml", "c.yaml"]:
            self.assertIn(str(launcher / name), cmd)
        # The user's own arguments are passed on as written and win.
        self.assertEqual(launch_builder_module.LaunchCommandBuilder._arg_value(cmd, "--output-directory"), "own")

    def test_database_url_round_trips_special_characters_without_collisions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").touch()
            for name in ["user?profile", "user%3Fprofile"]:
                with self.subTest(name=name):
                    if os.name == "nt" and "?" in name:
                        self.skipTest("Windows file names cannot contain '?'")
                    user = root / name
                    runtime = Namespace(database_url=None, user_directory=str(user))
                    # SQLAlchemy 2.0 cannot round-trip '?' in a filename. Fail
                    # clearly on those versions rather than silently sharing a DB.
                    sample = (user / "test.db").as_posix()
                    serialized = URL.create("sqlite", database=sample).render_as_string()
                    if make_url(serialized).database != sample:
                        with self.assertRaisesRegex(ValueError, "SQLAlchemy.*database path"):
                            self.build_command(root, runtime=runtime)
                        self.assertFalse(user.exists())
                        continue
                    databases = []
                    for worker_id in ["worker-a", "worker-b"]:
                        cmd = self.build_command(root, {"id": worker_id, "port": 8190}, runtime)
                        url = cmd[cmd.index("--database-url") + 1]
                        database = make_url(url).database
                        self.assertEqual(Path(database).parent, user / "distributed/workers")
                        engine = create_engine(url)
                        try:
                            with engine.connect() as connection:
                                actual = connection.exec_driver_sql("PRAGMA database_list").one()[2]
                                self.assertEqual(Path(actual), Path(database))
                        finally:
                            engine.dispose()
                        databases.append(database)
                    self.assertNotEqual(*databases)

    def test_explicit_database_and_disabled_assets_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").touch()
            for extra in ["--database-url sqlite:///explicit.db", "--database-url=sqlite:///explicit.db", "--disable-assets"]:
                with self.subTest(extra=extra):
                    cmd = self.build_command(root, {"id": "worker-a", "port": 8190, "extra_args": extra})
                    self.assertEqual(sum(arg.split("=")[0] == "--database-url" for arg in cmd), 0 if extra == "--disable-assets" else 1)
                    self.assertFalse((root / "user").exists())

    def test_older_comfyui_without_database_flag_keeps_existing_command(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").touch()
            cmd = self.build_command(root, runtime=Namespace())
            self.assertNotIn("--database-url", cmd)
            self.assertFalse((root / "user").exists())

    def test_worker_id_cannot_escape_database_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").touch()
            databases = []
            for worker_id in ["../outside", "a/b", "a_b"]:
                cmd = self.build_command(root, {"id": worker_id, "port": 8190})
                path = Path(_database_path(cmd[cmd.index("--database-url") + 1]))
                self.assertTrue(path.is_relative_to(root / "user"))
                databases.append(path)
            self.assertEqual(len(set(databases)), 3)

    def test_extra_args_cannot_silently_override_the_configured_port(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").touch()
            for extra in ["--port 8189", "--port=8189", "--por 8189", "--po=8189"]:
                with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "configured worker port"):
                    self.build_command(root, {"id": "worker-a", "port": 8190, "extra_args": extra})

    def test_extra_args_keep_windows_paths_and_shell_characters(self):
        split = launch_builder_module._split_extra_args
        self.assertEqual(
            split(r'--output-directory D:\ComfyOut --temp-directory "C:\Program Files (x86)\Tmp"', windows=True),
            ["--output-directory", r"D:\ComfyOut", "--temp-directory", r"C:\Program Files (x86)\Tmp"],
        )
        self.assertEqual(split(r'--input-directory="E:\In Put"', windows=True), [r"--input-directory=E:\In Put"])
        self.assertEqual(split("--preview-method auto 'a b'", windows=False), ["--preview-method", "auto", "a b"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").touch()
            cmd = self.build_command(root, {"id": "worker-a", "port": 8190, "extra_args": "--output-directory '/out (1)'"})
            self.assertIn("/out (1)", cmd)

    def test_inherits_runtime_layout_args_for_desktop(self):
        builder = launch_builder_module.LaunchCommandBuilder()
        runtime_args = Namespace(
            listen="127.0.0.1",
            base_directory="C:/Users/test/ComfyUI",
            temp_directory=None,
            input_directory="C:/Users/test/ComfyUI/input",
            output_directory="C:/Users/test/ComfyUI/output",
            user_directory="C:/Users/test/ComfyUI/user",
            front_end_root="C:/Program Files/ComfyUI/web_custom_versions/desktop_app",
            extra_model_paths_config=[["C:/Users/test/AppData/Roaming/ComfyUI/extra_models_config.yaml"]],
            enable_manager=True,
            disable_manager_ui=False,
            enable_manager_legacy_ui=False,
            windows_standalone_build=True,
            log_stdout=True,
            verbose="INFO",
            enable_cors_header="*",
        )
        comfy_module = types.ModuleType("comfy")
        comfy_cli_args = types.ModuleType("comfy.cli_args")
        comfy_cli_args.args = runtime_args

        worker_config = {
            "port": 9001,
            "extra_args": "--preview-method auto",
        }

        main_py = os.path.join("/desktop/ComfyUI", "main.py")

        def fake_exists(path):
            return path == main_py

        with patch.dict(
            sys.modules,
            {"comfy": comfy_module, "comfy.cli_args": comfy_cli_args},
            clear=False,
        ), patch.object(launch_builder_module.os.path, "exists", side_effect=fake_exists):
            cmd = builder.build_launch_command(worker_config, "/desktop/ComfyUI")

        self.assertEqual(cmd[:2], ["/usr/bin/test-python", main_py])
        self.assertIn("--listen", cmd)
        self.assertIn("127.0.0.1", cmd)
        self.assertIn("--base-directory", cmd)
        self.assertIn(os.path.abspath("C:/Users/test/ComfyUI"), cmd)
        self.assertIn("--input-directory", cmd)
        self.assertIn("--output-directory", cmd)
        self.assertIn("--user-directory", cmd)
        self.assertIn("--front-end-root", cmd)
        self.assertIn("--extra-model-paths-config", cmd)
        self.assertIn(os.path.abspath("C:/Users/test/AppData/Roaming/ComfyUI/extra_models_config.yaml"), cmd)
        self.assertIn("--enable-manager", cmd)
        self.assertIn("--windows-standalone-build", cmd)
        self.assertIn("--log-stdout", cmd)
        self.assertIn("--disable-auto-launch", cmd)
        self.assertIn("--enable-cors-header", cmd)
        self.assertIn("*", cmd)
        self.assertIn("--port", cmd)
        self.assertIn("9001", cmd)
        self.assertNotIn("--auto-launch", cmd)


class ProcessLaunchPortTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        policy = Path(self.temp.name) / "policy.json"
        policy.touch(mode=0o600)
        policy.write_text('{"version":1,"workers":[{"id":"manual","type":"local","port":8190,'
                          '"allow_lan":false,"launch":true,"cuda_device":0}]}')
        env = patch.dict(os.environ, {"COMFYUI_DISTRIBUTED_POLICY": str(policy)})
        env.start()
        self.addCleanup(env.stop)

    def test_unapproved_launch_stops_before_command_or_spawn(self):
        lifecycle = _load_process_module("lifecycle.py")
        manager = types.SimpleNamespace(find_comfy_root=lambda: self.temp.name, processes={})
        with patch.object(lifecycle.subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(ValueError, "approval"):
                lifecycle.ProcessLifecycle(manager).launch_worker({"id": "manual", "port": 8190, "allow_lan": True})
            spawn.assert_not_called()

    def test_launch_before_master_listens_uses_configured_master_port(self):
        lifecycle_module = _load_process_module("lifecycle.py")
        cli_args = types.ModuleType("comfy.cli_args")
        cli_args.args = Namespace(port=8189)
        for missing in [AttributeError("PromptServer has no port"), None]:
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as directory:
                manager = types.SimpleNamespace(
                    find_comfy_root=lambda: directory,
                    build_launch_command=lambda _worker, _root: ["python", "main.py"],
                    processes={}, save_processes=lambda: None,
                )
                with patch.dict(sys.modules, {"comfy": types.ModuleType("comfy"), "comfy.cli_args": cli_args}), \
                     patch.object(lifecycle_module, "get_server_port", side_effect=missing if isinstance(missing, Exception) else None, return_value=None), \
                     patch.object(lifecycle_module, "validate_worker_port") as validate, \
                     patch.object(lifecycle_module.subprocess, "Popen", return_value=types.SimpleNamespace(pid=1234)) as spawn:
                    pid = lifecycle_module.ProcessLifecycle(manager).launch_worker({"id": "manual", "port": 8190})
                validate.assert_called_once_with({"id": "manual", "port": 8190}, 8189, [])
                spawn.assert_called_once()
                self.assertEqual(pid, 1234)

    def test_pre_listen_launch_still_rejects_the_configured_master_port(self):
        lifecycle_module = _load_process_module("lifecycle.py")
        cli_args = types.ModuleType("comfy.cli_args")
        cli_args.args = Namespace(port=8189)
        manager = types.SimpleNamespace(find_comfy_root=lambda: "/ComfyUI", processes={})
        with patch.dict(sys.modules, {"comfy": types.ModuleType("comfy"), "comfy.cli_args": cli_args}), \
             patch.object(lifecycle_module, "get_server_port", side_effect=AttributeError("port")), \
             patch.object(lifecycle_module.subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(ValueError, "master port 8189"):
                lifecycle_module.ProcessLifecycle(manager).launch_worker({"id": "manual", "port": 8189})
        spawn.assert_not_called()

    def test_conflict_is_rejected_before_building_or_spawning(self):
        lifecycle_module = _load_process_module("lifecycle.py")
        manager = types.SimpleNamespace(find_comfy_root=lambda: "/ComfyUI", processes={})
        with patch.object(lifecycle_module.subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(ValueError, "master port 8189"):
                lifecycle_module.ProcessLifecycle(manager).launch_worker({"id": "manual", "port": 8189})
        spawn.assert_not_called()
        self.assertEqual(manager.processes, {})

    def test_concurrent_launches_of_one_worker_start_one_process(self):
        import threading
        lifecycle_module = _load_process_module("lifecycle.py")
        with tempfile.TemporaryDirectory() as directory:
            manager = types.SimpleNamespace(
                find_comfy_root=lambda: directory,
                build_launch_command=lambda _worker, _root: ["python", "main.py", "--port", "8190"],
                processes={}, save_processes=lambda: None,
            )
            pids = iter([1000, 1001])
            spawned, errors = [], []

            def fake_popen(*_args, **_kwargs):
                time.sleep(0.05)  # Widen the window between the check and the record.
                pid = next(pids)
                spawned.append(pid)
                return types.SimpleNamespace(pid=pid, poll=lambda: None)

            lifecycle = lifecycle_module.ProcessLifecycle(manager)

            def launch():
                try:
                    lifecycle.launch_worker({"id": "manual", "port": 8190})
                except ValueError as exc:
                    errors.append(str(exc))

            with patch.object(lifecycle_module, "validate_worker_port"), \
                 patch.object(lifecycle_module, "get_process_create_time", return_value=None, create=True), \
                 patch.object(lifecycle_module.subprocess, "Popen", side_effect=fake_popen):
                threads = [threading.Thread(target=launch) for _ in range(2)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
            self.assertEqual(spawned, [1000])
            self.assertEqual(errors, ["Worker is already running"])
            self.assertEqual(manager.processes["manual"]["pid"], 1000)
            self.assertIn("_manual_", os.path.basename(manager.processes["manual"]["log_file"]))

    def test_available_port_reaches_existing_launch_path(self):
        lifecycle_module = _load_process_module("lifecycle.py")
        with tempfile.TemporaryDirectory() as directory:
            manager = types.SimpleNamespace(
                find_comfy_root=lambda: directory,
                build_launch_command=lambda _worker, _root: ["python", "main.py", "--port", "8190"],
                processes={}, save_processes=lambda: None,
            )
            with patch.object(lifecycle_module, "validate_worker_port") as validate, \
                 patch.object(lifecycle_module.subprocess, "Popen", return_value=types.SimpleNamespace(pid=1234)) as spawn:
                pid = lifecycle_module.ProcessLifecycle(manager).launch_worker({"id": "manual", "port": 8190})
            validate.assert_called_once_with({"id": "manual", "port": 8190}, 8189, [])
            spawn.assert_called_once()
            self.assertEqual(pid, 1234)
            self.assertEqual(manager.processes["manual"]["pid"], 1234)


class WorkerDeviceEnvironmentTests(unittest.TestCase):
    def worker_env(self, master_env):
        lifecycle_module = _load_process_module("lifecycle.py")
        with tempfile.TemporaryDirectory() as directory:
            manager = types.SimpleNamespace(
                find_comfy_root=lambda: directory,
                build_launch_command=lambda _worker, _root: ["python", "main.py", "--port", "8190"],
                processes={}, save_processes=lambda: None,
            )
            with patch.dict(os.environ, master_env, clear=True), \
                 patch.object(lifecycle_module, "validate_worker_port"), \
                 patch.object(lifecycle_module.subprocess, "Popen", return_value=types.SimpleNamespace(pid=1234)) as spawn:
                lifecycle_module.ProcessLifecycle(manager).launch_worker(
                    {"id": "manual", "port": 8190, "cuda_device": 1}
                )
        return spawn.call_args.kwargs["env"]

    def test_worker_gpu_replaces_the_masters_rocm_and_ascend_selection(self):
        # What ComfyUI's --cuda-device 0 leaves in the master's environment.
        names = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES")
        env = self.worker_env({name: "0" for name in names})
        self.assertEqual([env[name] for name in names], ["1", "1", "1"])

    def test_unset_rocm_and_ascend_selection_stays_unset(self):
        env = self.worker_env({})
        self.assertNotIn("HIP_VISIBLE_DEVICES", env)
        self.assertNotIn("ASCEND_RT_VISIBLE_DEVICES", env)

    def test_worker_does_not_get_the_model_transfer_variables(self):
        secrets = {"COMFYUI_DISTRIBUTED_MODEL_KEY": "k" * 40, "COMFYUI_DISTRIBUTED_ACCEPT_MODELS": "1"}
        env = self.worker_env({**secrets, "COMFYUI_OTHER": "stays"})
        self.assertFalse(set(secrets) & set(env))
        self.assertEqual(env["COMFYUI_OTHER"], "stays")


if __name__ == "__main__":
    unittest.main()
