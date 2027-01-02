"""Staging-only setuptools shim for the native ``torch-aurora`` wheel.

Copied into a temporary staging directory as ``setup.py`` by
``packaging/build-torch-aurora-wheel.sh`` and offline packaging tests so
setuptools produces a platform/ABI-tagged binary wheel
(``Root-Is-Purelib: false``) while keeping ``torch_aurora/pyproject.toml``
metadata and ``[project.entry-points."torch.backends"]`` untouched.
"""

import sysconfig
from setuptools import Distribution, setup

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


class PlatformWheel(_bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        python, abi, plat = super().get_tag()
        if python.startswith("py"):
            ver = sysconfig.get_config_var("py_version_nodot") or ""
            if ver:
                python = f"cp{ver}"
                abi = f"cp{ver}"
        return python, abi, plat


if __name__ == "__main__":
    setup(distclass=BinaryDistribution, cmdclass={"bdist_wheel": PlatformWheel})
