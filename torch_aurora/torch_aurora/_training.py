"""Compatibility shim redirecting ``torch_aurora._training`` to ``aurora_training._training``."""

from __future__ import annotations

import sys

import aurora_training._training as _impl

sys.modules[__name__] = _impl
