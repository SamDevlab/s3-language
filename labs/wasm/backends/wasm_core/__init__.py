"""Compatibility alias: the WebAssembly Core backend moved to bootstrap.s3.backends.wasm_core in v1.2.0.

The alias makes ``labs.wasm.backends.wasm_core`` the very same module object, so
existing imports, attribute access and monkeypatching keep working.
"""

import sys

from bootstrap.s3.backends import wasm_core as _wasm_core

sys.modules[__name__] = _wasm_core
