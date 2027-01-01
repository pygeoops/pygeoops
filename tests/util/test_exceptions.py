"""Tests for pygeoops.util._exceptions."""

import pytest
import shapely

import pygeoops
from pygeoops.util._exceptions import find_stack_level


def test_find_stack_level_direct_call():
    """Called directly from a test, the first frame outside pygeoops is the test
    itself, so the returned stacklevel is 1."""
    assert find_stack_level() == 1


def test_find_stack_level_warning_attribution():
    """A warning issued with stacklevel=find_stack_level() points at the caller,
    also when the caller is outside the pygeoops package directory."""
    boxes = [shapely.box(0, 0, 5, 5), shapely.box(5, 0, 10, 5)]
    with pytest.warns(UserWarning, match="Invalid MultiPolygon") as record:
        pygeoops.collect(boxes, on_invalid="warn")
    assert record.list[0].filename.endswith("test_exceptions.py")
