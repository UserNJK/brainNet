"""Every public module of the installed package imports, and only the package ships.

These run against whatever `bioneuron` is installed (editable or wheel), so they
also catch a module left out of the wheel or an import that only worked from the
old flat src/ layout.
"""
import importlib
import importlib.resources

import pytest

import bioneuron

PUBLIC_MODULES = [
    "bioneuron",
    "bioneuron.core",
    "bioneuron.sparse_synapses",
    "bioneuron.neurochemistry",
    "bioneuron.closed_loop",
    "bioneuron.cortex",
    "bioneuron.cli",
    "bioneuron.pattern_battery",
    "bioneuron.awareness_battery",
    "bioneuron.desire_battery",
]

# Study code that lives in experiments/ and must never be importable from the package.
NOT_IN_PACKAGE = ["agents", "lobe", "lobe_gpu", "run_pattern_study", "run_lr_sweep",
                  "run_agent_demo", "run_desire_study", "run_passkey"]


@pytest.mark.parametrize("name", PUBLIC_MODULES)
def test_public_module_imports(name):
    mod = importlib.import_module(name)
    assert mod.__name__ == name


def test_version_is_1_8_0():
    assert bioneuron.__version__ == "1.8.0"


def test_every_name_in_all_exists():
    missing = [n for n in bioneuron.__all__ if not hasattr(bioneuron, n)]
    assert not missing, missing


@pytest.mark.parametrize("name", NOT_IN_PACKAGE)
def test_study_code_is_not_part_of_the_package(name):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"bioneuron.{name}")


def test_py_typed_marker_is_installed():
    assert importlib.resources.files("bioneuron").joinpath("py.typed").is_file()


def test_cli_prints_the_version(capsys):
    from bioneuron.cli import main
    assert main(["version"]) == 0
    assert capsys.readouterr().out.strip() == "bioneuron 1.8.0"
