r"""Check that the installed ``batchtensor`` package works.

The script is run by the CI against a package that is *installed* (built
from the source distribution or the wheel, or downloaded from PyPI), not
against the source tree. It is a standalone script, not a pytest module:
it must run in an environment where only ``batchtensor`` (and the
requested extras) are installed, so it does not import ``pytest``, and it
does not import an optional library at module level.

Usage::

    python tests/package/checks.py                  # no extra
    python tests/package/checks.py --extra numpy    # numpy is required
    python tests/package/checks.py --extra all      # every extra is required

A check on an optional library is skipped (and reported as skipped) when
the library is not installed, unless the extra that provides it was
requested with ``--extra``: then a missing library is a failure.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import logging
import pkgutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from coola.equality import objects_are_equal

import batchtensor
from batchtensor import nested, tensor
from batchtensor.utils.structure import apply_to_tensors

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import FunctionType

logger = logging.getLogger(__name__)

PACKAGE = "batchtensor"

# Extra name -> module that the extra installs.
EXTRA_MODULES = {"numpy": "numpy"}

# Modules that must not be imported by ``import batchtensor.<module>``. ``numpy`` is not in the list
# because ``torch`` imports it when it is installed.
LAZY_MODULES = ("pytest",)

REQUIRED_EXTRAS: set[str] = set()


class SkipCheckError(Exception):
    r"""Raised by a check that cannot run in this environment."""


def is_installed(module: str) -> bool:
    r"""Indicate if a module can be imported, without importing it."""
    return importlib.util.find_spec(module) is not None


def require(extra: str) -> None:
    r"""Make sure a check can run with the library of an extra.

    Args:
        extra: The name of the extra.

    Raises:
        SkipCheckError: If the library is not installed and the extra
            was not requested.
        ModuleNotFoundError: If the library is not installed and the
            extra was requested.
    """
    module = EXTRA_MODULES[extra]
    if is_installed(module):
        return
    if extra in REQUIRED_EXTRAS:
        msg = f"the extra {extra!r} was requested but {module!r} is not installed"
        raise ModuleNotFoundError(msg)
    msg = f"{module!r} is not installed"
    raise SkipCheckError(msg)


#################################
#     Checks of the package     #
#################################


def is_editable_install() -> bool:
    r"""Indicate if ``batchtensor`` is installed in editable mode (PEP
    610)."""
    text = importlib.metadata.distribution(PACKAGE).read_text("direct_url.json")
    return bool(text) and bool(json.loads(text or "{}").get("dir_info", {}).get("editable"))


def check_install_location() -> None:
    r"""Check that ``batchtensor`` is imported from the installed
    package, not from the source tree.

    An editable install is imported from the source tree by design, so
    the check is skipped.
    """
    if is_editable_install():
        msg = "editable install"
        raise SkipCheckError(msg)

    location = Path(batchtensor.__file__).resolve()
    source_tree = Path(__file__).resolve().parents[2] / "src"
    assert source_tree not in location.parents, (
        f"batchtensor is imported from the source tree: {location}"
    )


def check_metadata() -> None:
    r"""Check the metadata of the installed distribution."""
    metadata = importlib.metadata.metadata(PACKAGE)
    assert metadata["Name"] == PACKAGE
    assert metadata["Requires-Python"], "Requires-Python is missing"
    assert metadata["License-Expression"] or metadata["License"], "the license is missing"
    installed = importlib.metadata.version(PACKAGE)
    assert installed != "0.0.0", "the version is the fallback of an uninstalled package"
    assert batchtensor.__version__ == installed, f"{batchtensor.__version__!r} != {installed!r}"


def check_distribution_files() -> None:
    r"""Check that the typing marker and the license are shipped."""
    assert (Path(batchtensor.__file__).parent / "py.typed").is_file(), "py.typed is missing"
    files = {str(f) for f in importlib.metadata.files(PACKAGE) or []}
    assert any(f.endswith("LICENSE") for f in files), "LICENSE is missing"


def check_extras_installed() -> None:
    r"""Check that the distribution of each requested extra is
    installed."""
    missing = []
    for extra in sorted(REQUIRED_EXTRAS):
        try:
            importlib.metadata.version(extra)
        except importlib.metadata.PackageNotFoundError:
            missing.append(extra)
    assert not missing, f"the packages of the extras are not installed: {missing}"


def check_import_all_modules() -> None:
    r"""Check that every module of the package can be imported.

    This catches a module that is missing from the sdist or the wheel.
    """
    package = importlib.import_module(PACKAGE)
    failures = []
    for info in pkgutil.walk_packages(package.__path__, prefix=f"{PACKAGE}."):
        try:
            importlib.import_module(info.name)
        except Exception as exc:  # noqa: BLE001  an import can raise anything
            failures.append(f"{info.name}: {type(exc).__name__}: {exc}")
    assert not failures, "failed to import:\n" + "\n".join(failures)


def check_lazy_imports() -> None:
    r"""Check that importing the subpackages does not import
    ``pytest``."""
    package = importlib.import_module(PACKAGE)
    for info in pkgutil.iter_modules(package.__path__, prefix=f"{PACKAGE}."):
        importlib.import_module(info.name)
    imported = [name for name in LAZY_MODULES if name in sys.modules]
    assert not imported, f"imported by the package at import time: {imported}"


################################
#     Checks of the features   #
################################


def check_nested() -> None:
    r"""Check the ``batchtensor.nested`` package."""
    assert objects_are_equal(
        nested.index_select_along_batch(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([[5], [4], [3], [2], [1]]),
            },
            torch.tensor([4, 3, 2, 1, 0]),
        ),
        {
            "a": torch.tensor([[8, 9], [6, 7], [4, 5], [2, 3], [0, 1]]),
            "b": torch.tensor([[1], [2], [3], [4], [5]]),
        },
    )


def check_nested_numpy() -> None:
    r"""Check the conversion of nested structures with NumPy."""
    require("numpy")
    np = importlib.import_module("numpy")

    assert objects_are_equal(
        nested.from_numpy({"a": np.ones((2, 3)), "b": [np.zeros(2)]}),
        {"a": torch.ones(2, 3, dtype=torch.float64), "b": [torch.zeros(2, dtype=torch.float64)]},
    )
    assert objects_are_equal(
        nested.to_numpy({"a": torch.ones(2, 3)}),
        {"a": np.ones((2, 3), dtype=np.float32)},
    )


def check_tensor() -> None:
    r"""Check the ``batchtensor.tensor`` package."""
    assert objects_are_equal(
        tensor.index_select_along_batch(
            torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), torch.tensor([4, 3, 2, 1, 0])
        ),
        torch.tensor([[8, 9], [6, 7], [4, 5], [2, 3], [0, 1]]),
    )


def check_utils() -> None:
    r"""Check the ``batchtensor.utils`` package."""
    assert objects_are_equal(
        apply_to_tensors({"a": torch.ones(2), "b": [torch.zeros(1)]}, torch.neg),
        {"a": -torch.ones(2), "b": [-torch.zeros(1)]},
    )


CHECKS: tuple[FunctionType, ...] = (
    check_install_location,
    check_metadata,
    check_distribution_files,
    check_extras_installed,
    check_lazy_imports,
    check_import_all_modules,
    check_nested,
    check_nested_numpy,
    check_tensor,
    check_utils,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    r"""Parse the command line arguments.

    Args:
        argv: The arguments. ``None`` means ``sys.argv[1:]``.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        help="extra installed with the package: its library must be importable. "
        "Can be repeated or comma-separated; 'all' means every extra; '' means none.",
    )
    return parser.parse_args(argv)


def get_required_extras(values: Sequence[str]) -> set[str]:
    r"""Get the extras whose library is required.

    Args:
        values: The values of ``--extra``.

    Returns:
        The names of the extras.
    """
    extras = {e.strip() for value in values for e in value.split(",") if e.strip()}
    if "all" in extras:
        extras = (extras - {"all"}) | set(EXTRA_MODULES)
    # An extra without an optional library has nothing to check.
    extras &= set(EXTRA_MODULES)
    return extras


def main(argv: Sequence[str] | None = None) -> int:
    r"""Run all the package checks.

    Args:
        argv: The command line arguments.

    Returns:
        The exit code: ``0`` if no check failed, ``1`` otherwise.
    """
    REQUIRED_EXTRAS.update(get_required_extras(parse_args(argv).extra))
    logger.info("Required extras: %s", sorted(REQUIRED_EXTRAS) or "none")
    failed, skipped = [], []
    for check in CHECKS:
        name = check.__name__
        try:
            check()
        except SkipCheckError as exc:
            skipped.append(name)
            logger.info("⏭️  %s skipped: %s", name, exc)
        except Exception:
            failed.append(name)
            logger.exception("❌ %s failed", name)
        else:
            logger.info("✅ %s passed", name)
    passed = len(CHECKS) - len(failed) - len(skipped)
    logger.info("%d passed, %d skipped, %d failed", passed, len(skipped), len(failed))
    if failed:
        logger.error("❌ Package check failed: %s", ", ".join(failed))
        return 1
    logger.info("✅ All package checks passed successfully!")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main())
