# Iris 3B support for Forge Neo
# The iris UI preset in both preset systems of Forge Neo: the registry (register_arch, from on_ui_settings) and the
# older per-architecture tables (PresetArch member + presets.register).

import enum
import importlib
import sys
import types
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from forge_stubs import module

SAMPLING = {"sampler", "scheduler", "step", "cfg", "width", "height", "batch_size", "dcfg", "shift"}


def samplers(*names):
    return module("modules.sd_samplers", all_samplers_map={n: object() for n in names})


def registry(builtin=("sd", "krea")):
    registered = {}

    class PresetArch:
        @staticmethod
        def choices():
            return list(builtin) + list(registered)

    def register_arch(arch, preset):
        assert arch not in PresetArch.choices()
        registered[arch] = preset

    return module("modules_forge.presets", PresetArch=PresetArch, register_arch=register_arch), registered


def callbacks():
    added = []
    return module("modules.script_callbacks", on_ui_settings=added.append), added


@contextmanager
def loaded(stubs):
    """forge_iris.native.presets imported against the stubs; the real modules and the package attribute come back on
    exit, so other tests never see this copy."""
    package = importlib.import_module("forge_iris.native")
    original = getattr(package, "presets", None)
    with patch.dict(sys.modules, stubs):
        sys.modules.pop("forge_iris.native.presets", None)
        yield importlib.import_module("forge_iris.native.presets")
    if original is not None:
        package.presets = original
    elif hasattr(package, "presets"):
        del package.presets


class TestRegistry(unittest.TestCase):
    def stubs(self, presets_module, *sampler_names):
        script_callbacks, added = callbacks()
        stubs = {"modules": module("modules"), "modules_forge": module("modules_forge"),
                 "modules_forge.presets": presets_module, "modules.sd_samplers": samplers(*sampler_names),
                 "modules.script_callbacks": script_callbacks}
        return stubs, added

    def test_registers_at_ui_settings(self):
        presets_module, registered = registry()
        stubs, added = self.stubs(presets_module, "Euler", "Iris DPM++ 2M")
        with loaded(stubs) as presets:
            self.assertTrue(presets.uses_registry())
            presets.register()  # the tables' path does nothing here
            self.assertEqual(registered, {})
            presets.hook()
            self.assertEqual(len(added), 1)
            added[0]()
            added[0]()  # a second UI build in the same run: already there, no error
        preset = registered["iris"]
        self.assertEqual((preset["name"], preset["arch"]), ("Iris 3B", "iris"))
        self.assertEqual((preset["t2i"]["sampler"], preset["t2i"]["scheduler"], preset["t2i"]["step"],
                          preset["t2i"]["cfg"]), ("Iris DPM++ 2M", "Iris", 50, 3.0))
        self.assertEqual(preset["hr"]["sampler"], "Use same sampler")
        self.assertNotIn("shift", preset)
        for part in ("t2i", "hr", "i2i"):
            self.assertLessEqual(set(preset[part]), SAMPLING)
            self.assertEqual((preset[part]["width"], preset[part]["height"]), (0, 0))

    def test_falls_back_to_euler(self):
        presets_module, registered = registry()
        stubs, added = self.stubs(presets_module, "Euler")
        with loaded(stubs) as presets:
            presets.hook()
            added[0]()
        self.assertEqual(registered["iris"]["t2i"]["sampler"], "Euler")

    def test_leaves_a_built_in_iris_alone(self):
        presets_module, registered = registry(builtin=("sd", "iris"))
        stubs, added = self.stubs(presets_module, "Iris DPM++ 2M")
        with loaded(stubs) as presets:
            presets.hook()
            added[0]()
        self.assertEqual(registered, {})


class TestTables(unittest.TestCase):
    def test_adds_member_and_options(self):
        PresetArch = enum.Enum("PresetArch", {"sd": 1, "krea": 2})
        tables = {name: {} for name in ("SAMPLERS", "SCHEDULERS", "STEPS", "CFG")}

        def register(templates):
            for arch in PresetArch:
                templates[f"{arch.name}_t2i_step"] = types.SimpleNamespace(default=tables["STEPS"].get(arch, 20))
                templates[f"forge_checkpoint_{arch.name}"] = types.SimpleNamespace(default=None)

        added = {}
        opts = types.SimpleNamespace(data_labels={}, add_option=added.__setitem__)
        stubs = {"modules": module("modules"), "modules_forge": module("modules_forge"),
                 "modules_forge.presets": module("modules_forge.presets", PresetArch=PresetArch, register=register,
                                                 **tables),
                 "modules.sd_samplers": samplers("Iris DPM++ 2M"), "modules.shared": module("modules.shared", opts=opts)}
        with loaded(stubs) as presets:
            self.assertFalse(presets.uses_registry())
            presets.hook()  # nothing to hook without the registry
            presets.register()
        self.assertIn("iris", PresetArch.__members__)
        self.assertEqual(tables["SAMPLERS"][PresetArch["iris"]], "Iris DPM++ 2M")
        self.assertEqual(sorted(added), ["forge_checkpoint_iris", "iris_t2i_step"])
        self.assertEqual(added["iris_t2i_step"].default, 50)


if __name__ == "__main__":
    unittest.main()
