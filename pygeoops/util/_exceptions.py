"""Exception and warning helpers for internal use."""

import os
import sys
from pathlib import Path

import pygeoops


def find_stack_level() -> int:
    """Find the first place in the stack that is not inside the package.

    Adapted from pandas.util._exceptions.find_stack_level (BSD-3-Clause).

    The number of frames between a warning and its caller depends on the call
    path, so a fixed stacklevel cannot attribute the warning to the caller on
    all paths. Walk the stack instead and return the stacklevel that lands on
    the first frame outside the package.

    Must be called in the argument list of the warnings.warn call, from the
    frame that issues the warning. To copy this helper to another package,
    only the import at the top of this module needs to be changed.

    Returns:
        The stacklevel to pass to warnings.warn.
    """
    # Derive the package directory from the imported package, so the check also
    # works when the package is vendored or renamed. The trailing separator
    # prevents sibling directories (e.g. "<package>_extra") from matching.
    pkg_dir = str(Path(pygeoops.__file__).parent) + os.sep

    # Walk the stack manually instead of using inspect.stack(), which is slow:
    # https://stackoverflow.com/questions/17407119/python-inspect-stack-is-slow
    frame = sys._getframe()
    n = 0
    while frame is not None:
        fname = frame.f_code.co_filename
        if fname.startswith(pkg_dir):
            frame = frame.f_back
            n += 1
        else:
            break
    return n
