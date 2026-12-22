# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ensure Python 3.15 PEP 649 inspect.signature() never raises NameError on public APIs."""

import importlib
import inspect
import pkgutil

import aster


def test_public_modules_inspect_signature_has_no_name_errors():
    """Every function/method across aster modules must be inspectable via inspect.signature()."""
    failures: list[str] = []
    mod_names = ["aster"] + [
        info.name
        for info in pkgutil.walk_packages(aster.__path__, prefix="aster.")
        if not info.name.endswith(".__main__") and ".__main__." not in info.name
    ]

    for mname in mod_names:
        try:
            mod = importlib.import_module(mname)
        except ImportError:
            continue
        for name, obj in list(vars(mod).items()):
            if getattr(obj, "__module__", None) != mod.__name__:
                continue
            if inspect.isfunction(obj):
                try:
                    inspect.signature(obj)
                except (NameError, TypeError) as exc:
                    failures.append(f"{mname}.{name}: {type(exc).__name__}: {exc}")
            elif inspect.isclass(obj):
                for cname, mobj in list(vars(obj).items()):
                    fn = mobj
                    if isinstance(mobj, (staticmethod, classmethod)):
                        fn = mobj.__func__
                    elif isinstance(mobj, property):
                        fn = mobj.fget
                    if fn is not None and inspect.isfunction(fn):
                        try:
                            inspect.signature(fn)
                        except (NameError, TypeError) as exc:
                            failures.append(f"{mname}.{name}.{cname}: {type(exc).__name__}: {exc}")

    assert not failures, "inspect.signature() failed:\n" + "\n".join(failures)
