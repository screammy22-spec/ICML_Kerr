"""Reproducible workflows for neural black-hole ringdown calculations.

The package exposes the four workflows reported in the accompanying study and
records their configurations, execution environments, and generated outputs.
The numerical solvers and model implementations are provided by the project
modules that each workflow invokes.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("qnm-hybrid-ringdown")
except PackageNotFoundError:  # Package metadata is unavailable in a source checkout.
    __version__ = "1.0.0"

__all__ = ["__version__"]
