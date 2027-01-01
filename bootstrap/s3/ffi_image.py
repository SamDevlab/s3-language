"""Load a private image of an S3 FFI shared object.

Plain S3 FFI exports keep their runtime state (frame count and instruction
budget) per loaded image, and the instruction budget lasts for the image's
whole lifetime: repeated calls do not reset it (see ``FFIContract`` and
``test_repeated_serial_ffi_calls_preserve_process_budget_lifetime``).

``dlopen`` returns the already-loaded image when the same path is opened
again, so a trusted host that wants a new budget for a new logical
invocation has to load a new image. ``private_ffi_image`` copies the shared
object to a private path, loads that copy, and unloads and deletes it when
the block ends. Nothing inside the S3 code can reach this reset.
"""

from __future__ import annotations

import ctypes
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def private_ffi_image(shared_object: str | Path) -> Iterator[ctypes.CDLL]:
    """Yield a freshly loaded copy of ``shared_object`` with its own budget.

    Function pointers taken from the yielded library must not be used after
    the block ends, because the image is unloaded then.
    """

    source = Path(shared_object)
    workdir = Path(tempfile.mkdtemp(prefix="s3_ffi_image_"))
    try:
        private_copy = workdir / source.name
        shutil.copyfile(source, private_copy)
        library = ctypes.CDLL(str(private_copy))
        try:
            yield library
        finally:
            _unload(library)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _unload(library: ctypes.CDLL) -> None:
    handle = getattr(library, "_handle", 0)
    if not handle:
        return
    try:
        import _ctypes

        dlclose = _ctypes.dlclose
    except (ImportError, AttributeError):
        # Leaving the private copy loaded is safe; only its file is removed.
        return
    dlclose(handle)
    library._handle = 0
