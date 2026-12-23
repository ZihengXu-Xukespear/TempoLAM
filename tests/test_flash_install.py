import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("install_environment", ROOT / "scripts/install_environment.py")
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


class FlashInstallTests(unittest.TestCase):
    def test_source_build_commands_are_explicit(self):
        commands = installer.flash_repair_commands("venv/bin/python")
        self.assertIn("nvcc", commands[0][-1])
        install = commands[1]
        self.assertIn("--no-binary=flash-attn", install)
        self.assertIn("--no-deps", install)
        self.assertIn("--no-build-isolation", install)
        self.assertIn("--force-reinstall", install)
        self.assertIn("flash-attn==2.8.3", install)
        self.assertIn("import flash_attn", commands[2][-1])

    def test_default_commands_unchanged(self):
        commands = installer.install_commands("python", ROOT, ["robodojo-policy"], "cu128")
        self.assertFalse(any("--no-binary=flash-attn" in cmd for cmd in commands))

    def test_skip_flash_keeps_other_policy_dependencies(self):
        commands = installer.install_commands("python", ROOT, ["robodojo-policy"], "cu128", skip_flash=True)
        policy = next(cmd for cmd in commands if "mmengine==0.10.7" in cmd)
        self.assertIn("torch==2.8.0", policy)
        self.assertFalse(any(arg.startswith("flash-attn==") for arg in policy))
        self.assertIn("pip", commands[-1])

    def test_source_build_preflight_and_verification(self):
        commands = installer.install_commands("python", ROOT, ["robodojo-policy"], "cu128", flash_source=True)
        self.assertTrue(any("--no-binary=flash-attn" in cmd for cmd in commands))
        self.assertTrue(any("import flash_attn" in cmd[-1] for cmd in commands))
