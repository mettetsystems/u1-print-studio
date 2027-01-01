"""Host and image checks use simulated file trees. Never install or launch a GPU."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import vendor_assets


class VendorChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.dict(os.environ, ORCA_BIN="", U1_MODEL_GGUF=""))
        self.enterContext(patch("pod.orca_runtime.orca_bin", side_effect=lambda root: str(root / "vendor/orca/AppRun") if (root / "vendor/orca/AppRun").is_file() else None))
        self.enterContext(patch("pod.model_boot.find_qwen_gguf", return_value=None))
        self.enterContext(patch("pod.model_boot.find_dev_gguf", return_value=None))
        self.enterContext(patch("vendor_assets.shutil.which", return_value=None))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))
        manifest = (vendor_assets.ROOT / "pod/mcp.json").read_text()
        self.file("pod/mcp.json", manifest)
        for item in json.loads(manifest)["servers"]:
            self.file(item["command"][1])
        for file in ("pod/Containerfile", "pod/entrypoint.sh", "pod/mcp_runtime.py", "pod/orca_runtime.py", "pod/health.js", "pod/health.css", "check_freecad_mcp.py", "image_profiles.py",
                     ".agents/skills/u1-design-local/SKILL.md", ".agents/skills/u1-design/humanoid.md"):
            self.file(file)

    def file(self, name, contents="sample"):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(contents)
        path.chmod(0o755)
        return path

    def test_cpu_only_setup(self):
        self.assertFalse(vendor_assets.check("setup", self.root))
        self.file(".cad/bin/python")
        self.assertTrue(vendor_assets.check("setup", self.root))
        self.assertFalse(vendor_assets.check("setup", self.root, ["freecad"]))
        self.file("vendor/freecad/usr/bin/freecadcmd")
        self.assertTrue(vendor_assets.check("setup", self.root, ["freecad"]))

    def test_incomplete_flux_snapshot(self):
        with patch.dict(os.environ, U1_IMAGE_MODEL="test/model", HF_HUB_CACHE=str(self.root)):
            self.file("models--test--model/refs/main", "123")
            base = "models--test--model/snapshots/123"
            self.file(base + "/model_index.json")
            for component in ("vae", "text_encoder", "text_encoder_2"):
                self.file(f"{base}/{component}/model.safetensors")
            self.assertFalse(vendor_assets.image_profiles.installed("test/model"))
            self.file(base + "/transformer/model.safetensors")
            self.assertTrue(vendor_assets.image_profiles.installed("test/model"))

    def legacy(self):
        return """spec:
  containers:
  - name: studio
    env:
    - name: U1_MODEL_URL
      value: "http://127.0.0.1:8081"
    volumeMounts:
        - name: data
          mountPath: /app/data
  volumes:
        - name: data
          hostPath:
            path: /saved/data
            type: Directory
"""

    def test_legacy_pod_mount_upgrade(self):
        legacy = self.legacy()
        manifest = self.file("pod/pod.generated.yaml", legacy)
        with self.assertRaisesRegex(ValueError, "AppRun"):
            vendor_assets.restore_orca_mount(self.root)
        self.assertEqual(manifest.read_text(), legacy)
        self.file("vendor/orca/AppRun")
        vendor_assets.restore_orca_mount(self.root)
        updated = manifest.read_text()
        self.assertEqual(updated.count("- name: orca\n"), 2)
        for line in ("value: /opt/orca/AppRun", "mountPath: /opt/orca", "path: /saved/data",
                     'value: "http://127.0.0.1:8081"'):
            self.assertIn(line, updated)
        self.assertTrue(vendor_assets.check("build", self.root))
        vendor_assets.restore_orca_mount(self.root)
        self.assertEqual(manifest.read_text(), updated)
        for field in ("ORCA_BIN", "mountPath: /opt/orca", "value: /opt/orca/AppRun", "type: Directory"):
            manifest.write_text(updated.replace(field, field + "-wrong"))
            self.assertFalse(vendor_assets.check("build", self.root), field)

    def test_mount_upgrade_preserves_custom_install(self):
        custom = self.file("custom/orca-slicer")
        manifest = self.file("pod/pod.generated.yaml",
                             f"spec:\n  volumes:\n    - name: orca\n      hostPath:\n        path: {custom}\n")
        original = manifest.read_text()
        vendor_assets.restore_orca_mount(self.root)
        self.assertEqual(manifest.read_text(), original)

    def test_preflight(self):
        self.assertFalse(vendor_assets.check("build", self.root))
        self.file("vendor/orca/AppRun")
        self.assertFalse(vendor_assets.check("build", self.root))
        self.file("pod/pod.generated.yaml", self.legacy())
        vendor_assets.restore_orca_mount(self.root)
        self.assertTrue(vendor_assets.check("build", self.root))
        self.file("pod/mcp_freecad.py", "")
        self.assertFalse(vendor_assets.check("build", self.root))

    def test_strict_image_checks(self):
        self.assertFalse(vendor_assets.check("image", self.root))
        with patch("vendor_assets.shutil.which", side_effect=lambda key: "/bin/" + key):
            self.assertTrue(vendor_assets.check("image", self.root))
        self.assertFalse(vendor_assets.check("host", self.root, ["misspelled"]))

    def test_required_gpu_tree_needs_weights(self):
        self.file("vendor/orca/AppRun")
        self.file("pod/pod.generated.yaml", self.legacy())
        vendor_assets.restore_orca_mount(self.root)
        for path in (".venv/bin/python", "vendor/TripoSR/run.py", "vendor/TripoSR/tsr/system.py", "models/TripoSR/config.yaml"):
            self.file(path)
        self.assertFalse(vendor_assets.check("build", self.root, ["triposr"]))
        self.file("models/TripoSR/model.ckpt")
        self.assertTrue(vendor_assets.check("build", self.root, ["triposr"]))
