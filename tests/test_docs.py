"""The docs match the code, and their links resolve."""
import ast
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", ROOT / "serverless_bridge" / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
CODE_BLOCK = re.compile(r"^[ \t]*```.*?^[ \t]*```", re.M | re.S)


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def anchors(path):
    """The heading anchors GitHub generates for a markdown file."""
    seen, found = {}, set()
    for title in re.findall(r"^#{1,6}[ \t]+(.+?)[ \t]*$", CODE_BLOCK.sub("", read(path)), re.M):
        title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title).replace("`", "").replace("*", "")
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        found.add(f"{slug}-{count}" if count else slug)
    return found


class LinkTests(unittest.TestCase):
    def test_relative_links_and_anchors_resolve(self):
        broken = []
        for page in PAGES:
            text = re.sub(r"`[^`\n]*`", "", CODE_BLOCK.sub("", read(page)))
            for target in re.findall(r"\]\(([^)\s]+)", text) + re.findall(r"""(?:href|src)=["']([^"']+)""", text):
                if re.match(r"[a-z][a-z0-9+.-]*:", target):
                    continue
                name, _, anchor = target.partition("#")
                if name.startswith("/"):
                    linked = ROOT / name.lstrip("/")
                else:
                    linked = (page.parent / name) if name else page
                if not linked.exists() or (anchor and linked.suffix == ".md" and anchor not in anchors(linked)):
                    broken.append(f"{page.relative_to(ROOT)}: {target}")
        self.assertEqual(broken, [])

    def test_install_and_file_links_point_at_this_repository(self):
        self.assertIn("git clone https://github.com/speedyrulz/ComfyUI-Distributed.git", read("README.md"))
        for page in PAGES:
            self.assertNotRegex(read(page), r"robertvoy/ComfyUI-Distributed(\.git|/blob/|/tree/)", page.name)


class CoverageTests(unittest.TestCase):
    def test_every_public_node_is_in_the_readme(self):
        names = []
        for source in ("nodes/v3.py", "nodes/image_list.py"):
            for call in ast.walk(ast.parse(read(source))):
                if isinstance(call, ast.Call) and getattr(call.func, "attr", "") == "Schema":
                    values = {k.arg: k.value.value for k in call.keywords if isinstance(k.value, ast.Constant)}
                    if values.get("node_id") != "DistributedWorkerSink":
                        names.append(values["display_name"])
        self.assertEqual([name for name in names if f"**{name}**" not in read("README.md")], [])

    def test_node_count_in_the_migration_notes(self):
        registered = next(
            len(node.value.elts) for node in ast.parse(read("nodes/v3.py")).body
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "NODES")
        words = {12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen"}
        self.assertIn(f"registers {words.get(registered, registered)} nodes", read("docs/v3-migration.md"))

    def test_every_setting_the_api_accepts_is_documented(self):
        keys = next(
            ast.literal_eval(node.value) for node in ast.parse(read("api/config_routes.py")).body
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "_SETTINGS_FIELDS")
        doc = read("docs/comfyui-distributed-api.md")
        # has_auto_populated_workers is the panel's own bookkeeping.
        self.assertEqual(sorted(k for k in keys - {"has_auto_populated_workers"} if f"`{k}`" not in doc), [])

    def test_bundled_workflow_requirements_are_listed(self):
        readme = read("README.md").lower()
        core = {None, "comfy-core", "comfyui-distributed"}
        for path in (ROOT / "workflows").glob("*.json"):
            for node in json.loads(path.read_text(encoding="utf-8"))["nodes"]:
                pack = node.get("properties", {}).get("cnr_id")
                if pack and pack.lower() not in core:
                    self.assertIn(pack.lower(), readme, f"{path.name} needs {pack}")
                if "res_2s" in node.get("widgets_values", []):
                    self.assertIn("res4lyf, required", readme)

    def test_collector_per_gpu_outputs_are_described(self):
        for name in ("`worker_1`", "`worker_8`", "`worker_N`"):
            self.assertIn(name, read("README.md"))

    def test_validation_errors_and_worker_wait_are_documented(self):
        doc = read("docs/comfyui-distributed-api.md")
        statuses = doc[doc.index("### Status Codes"):doc.index("## Worker requirements")]
        self.assertIn("node_errors", statuses)
        self.assertIn("COMFYUI_JOB_POLL_MAX_ATTEMPTS", doc)


class FoldedSectionTests(unittest.TestCase):
    def test_community_projects_are_folded(self):
        readme = read("README.md")
        section = readme[readme.index("## Community projects"):readme.index("## Disclaimer")]
        self.assertLess(section.index("<details>"), section.index("ComfyUI-H3MC-Distributed"))


class LineEndingTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("git"), "needs git")
    def test_windows_checkout_keeps_shell_scripts_runnable(self):
        with tempfile.TemporaryDirectory() as temp:
            source, clone = Path(temp, "source"), Path(temp, "clone")
            (source / "scripts").mkdir(parents=True)
            for name in (".gitattributes", "scripts/test-web.sh"):
                if (ROOT / name).exists():
                    (source / name).write_bytes((ROOT / name).read_bytes().replace(b"\r\n", b"\n"))

            def git(*args):
                subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                                "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)

            git("init", "-q", str(source))
            git("-C", str(source), "add", "-A")
            git("-C", str(source), "commit", "-q", "-m", "files")
            git("clone", "-q", "-c", "core.autocrlf=true", str(source), str(clone))
            self.assertNotIn(b"\r", (clone / "scripts" / "test-web.sh").read_bytes())


if __name__ == "__main__":
    unittest.main()
