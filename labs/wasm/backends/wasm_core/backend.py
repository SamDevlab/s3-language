"""Compatibility alias for bootstrap.s3.backends.wasm_core.backend (moved in v1.2.0)."""

import sys

from bootstrap.s3.backends.wasm_core import backend as _backend

sys.modules[__name__] = _backend
