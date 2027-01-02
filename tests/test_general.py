"""Tests for functionalities in _general."""

import re
from typing import Any, cast

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely import (
    GeometryCollection,
    LinearRing,
    LineString,
    MultiLineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
)
from shapely.geometry.base import BaseGeometry

import pygeoops
from pygeoops import PrimitiveType
from pygeoops._compat import SHAPELY_GTE_2_1_0

MULTIPOLY_INVALID_1_COLLAPSING_LINE = MultiPolygon(
    [
        Polygon([(0, 0), (0, 10), (10, 0), (10, 10), (0, 0)]),
        Polygon([(1, 1), (2, 1), (3, 1)]),
    ]
)
LINESTRING_INVALID_2_COLLAPSING_POINT = MultiLineString(
    [
        LineString([(0, 0), (5, 0), (10, 0)]),
        LineString([(1, 1), (1, 1)]),
    ]
)
# Two touching boxes: merging them creates an invalid MultiPolygon (touching rings)
BOX0_5 = shapely.box(0, 0, 5, 5)
BOX5_10 = shapely.box(5, 0, 10, 5)
TOUCHING_POLYGONS = [BOX0_5, BOX5_10]


def test_collect():
    """Base tests."""
    # Test dealing with None/empty input
    # ----------------------------------
    assert pygeoops.collect(None) is None
    assert pygeoops.collect([]) is None
    assert pygeoops.collect([None]) is None
    # A single remaining geometry is returned as-is, even if it is empty
    assert pygeoops.collect([None, Polygon()]) == Polygon()
    # If only empty geometries remain, an empty geometry of the appropriate type is
    # returned
    assert pygeoops.collect([None, Polygon(), None, Polygon()]) == MultiPolygon()
    assert pygeoops.collect([Polygon(), Point()]) == GeometryCollection()
    # Empty geometries are dropped if non-empty geometries remain
    assert pygeoops.collect([Point((0, 0)), Polygon()]) == Point((0, 0))
    # A single empty geometry is returned as-is
    assert pygeoops.collect(Polygon()) == Polygon()

    # Test points
    # -----------
    point = Point((0, 0))
    assert pygeoops.collect(point) == point
    assert pygeoops.collect([point]) == point
    assert pygeoops.collect([point, point]) == MultiPoint([(0, 0), (0, 0)])

    # Test linestrings
    # ----------------
    line = LineString([(0, 0), (0, 1)])
    assert pygeoops.collect(line) == line
    assert pygeoops.collect([line]) == line
    assert pygeoops.collect([line, line]) == MultiLineString([line, line])

    # Test linear rings
    # -----------------
    # LinearRing is a LineString subclass, so rings collect as lines
    ring = LinearRing([(0, 0), (1, 0), (1, 1), (0, 0)])
    # A single ring is returned as-is
    assert pygeoops.collect([ring]) == ring
    # Multiple rings collect to a MultiLineString
    assert pygeoops.collect([ring, ring]) == MultiLineString([ring, ring])
    # Rings and linestrings mix
    assert pygeoops.collect([ring, line]) == MultiLineString([ring, line])
    # A ring combined with another primitivetype gives a GeometryCollection
    assert pygeoops.collect([ring, point]) == GeometryCollection([ring, point])
    # Empty rings are dropped like other empty geometries
    assert pygeoops.collect([LinearRing(), ring]) == ring
    # Only empty rings remain -> empty MultiLineString
    assert pygeoops.collect([LinearRing(), LinearRing()]) == MultiLineString()

    # Test polygons
    # -------------
    poly01 = shapely.box(0, 0, 1, 1)
    poly23 = shapely.box(2, 0, 3, 1)
    poly34 = shapely.box(3, 0, 4, 1)
    poly45 = shapely.box(4, 0, 5, 1)
    multipoly = MultiPolygon([poly23, poly45])
    assert pygeoops.collect(poly01) == poly01
    assert pygeoops.collect([poly01]) == poly01
    assert pygeoops.collect([poly23, poly45]) == multipoly
    # Adjacent polygons: would create invalid multipolygon so becomes GeometryCollection
    assert pygeoops.collect([poly34, poly45]) == GeometryCollection([poly34, poly45])

    # Test geometrycollection
    # -----------------------
    geometrycoll = GeometryCollection([point, line, poly01])
    assert pygeoops.collect(geometrycoll) == geometrycoll
    assert pygeoops.collect([geometrycoll]) == geometrycoll
    assert pygeoops.collect([point, line, poly01]) == geometrycoll
    assert pygeoops.collect([geometrycoll, line]) == GeometryCollection(
        [geometrycoll, line]
    )
    assert pygeoops.collect([poly01, multipoly]) == GeometryCollection(
        [poly01, multipoly]
    )

    # Test arraylike input
    # --------------------
    assert pygeoops.collect(gpd.GeoSeries([point, line, poly01])) == geometrycoll
    assert pygeoops.collect(np.array([point, line, poly01])) == geometrycoll

    # Test arraylike input, 0 dimension
    # ---------------------------------
    # Single geometry in ndarray -> 0 dim array: shapely functions return simple result
    assert pygeoops.collect(np.array(point)) == point
    assert pygeoops.collect(np.array(line)) == line
    assert pygeoops.collect(np.array(multipoly)) == multipoly

    # Test invalid input
    # ------------------
    with pytest.raises(ValueError, match="Invalid/unsupported geometry"):
        pygeoops.collect([point, 5])
    with pytest.raises(ValueError, match="Invalid/unsupported geometry"):
        pygeoops.collect(5)
    with pytest.raises(ValueError, match="Invalid/unsupported geometry"):
        pygeoops.collect("foo")


def test_collection_extract():
    """Base tests."""
    # Test None input
    # ---------------
    assert pygeoops.collection_extract(None, 1) is None
    assert pygeoops.collection_extract([None], 1) == [None]

    # None elements in array input are preserved
    result = pygeoops.collection_extract([None, Point((0, 0))], 1)
    assert isinstance(result, np.ndarray)
    assert result[0] is None
    assert result[1] == Point((0, 0))

    # Empty geometry input
    assert pygeoops.collection_extract(Polygon(), 3) == Polygon()
    assert pygeoops.collection_extract(Polygon(), 1) == Point()

    # primitivetype=0 keeps all geometries, but returns a copy with the same return
    # type as the other paths, so the result does not alias the input
    input_list = [Point(0, 0), Point(1, 1)]
    result = pygeoops.collection_extract(input_list, 0)
    assert isinstance(result, np.ndarray)
    assert result is not input_list
    assert result.tolist() == input_list
    # Same for GeoSeries input: a new GeoSeries with the same index and crs
    gseries = gpd.GeoSeries(input_list, index=[5, 6], crs="epsg:4326")
    result = pygeoops.collection_extract(gseries, 0)
    assert isinstance(result, gpd.GeoSeries)
    assert result is not gseries
    assert result.index.tolist() == [5, 6]
    assert result.crs == gseries.crs

    # Test dealing with points
    # ------------------------
    point = Point((0, 0))
    multipoint = MultiPoint([point, point])
    assert pygeoops.collection_extract(point, 1) == point
    assert pygeoops.collection_extract(multipoint, 1) == multipoint
    # No lines in a multipoint -> empty multitype of the asked type
    assert pygeoops.collection_extract(multipoint, 2) == MultiLineString()

    # Test dealing with 0 dim array/scalar
    # ------------------------------------
    assert pygeoops.collection_extract(np.array(point), 1) == point

    # Test dealing with mixed geometries
    # ----------------------------------
    line = LineString([(0, 0), (0, 1)])
    poly1 = shapely.box(0, 0, 1, 1)
    poly2 = shapely.box(2, 0, 3, 1)
    poly3 = shapely.box(4, 0, 5, 1)
    multipoly = MultiPolygon([poly2, poly3])
    geometrycoll = GeometryCollection([point, line, poly1, multipoly])
    assert pygeoops.collection_extract(geometrycoll, 1) == point
    assert pygeoops.collection_extract(geometrycoll, PrimitiveType.POINT) == point
    assert pygeoops.collection_extract(geometrycoll, 2) == line
    assert pygeoops.collection_extract(geometrycoll, PrimitiveType.LINESTRING) == line
    assert pygeoops.collection_extract(geometrycoll, 3) == shapely.MultiPolygon(
        [poly1, poly2, poly3]
    )
    assert pygeoops.collection_extract(
        geometrycoll, PrimitiveType.POLYGON
    ) == shapely.MultiPolygon([poly1, poly2, poly3])

    # Test dealing with deeper nested geometries
    # ------------------------------------------
    assert pygeoops.collection_extract(
        shapely.GeometryCollection(geometrycoll), 3
    ) == shapely.MultiPolygon([poly1, poly2, poly3])

    # Test dealing with empty parts in a geometrycollection
    # ------------------------------------------------------
    # Empty parts are dropped before merging, like collect does: shapely cannot
    # create multi-geometries with empty members. A single remaining part is
    # returned as-is.
    assert pygeoops.collection_extract(GeometryCollection([Point(), point]), 1) == point
    assert (
        pygeoops.collection_extract(GeometryCollection([Polygon(), poly1]), 3) == poly1
    )
    # An empty nested collection must not change the result
    assert (
        pygeoops.collection_extract(
            GeometryCollection([GeometryCollection(), point]), 1
        )
        == point
    )
    # All parts empty -> empty multitype of the asked type (collection input)
    assert (
        pygeoops.collection_extract(GeometryCollection([Point(), Point()]), 1)
        == MultiPoint()
    )
    assert (
        pygeoops.collection_extract(GeometryCollection([Polygon(), Polygon()]), 3)
        == MultiPolygon()
    )

    # Test dealing with single element ndarray (0 dimension)
    # ------------------------------------------------------
    assert pygeoops.collection_extract(np.array(point), 1) == point
    assert pygeoops.collection_extract(np.array(multipoint), 1) == multipoint
    assert pygeoops.collection_extract(np.array(multipoint), 2) == MultiLineString()

    assert pygeoops.collection_extract(np.array(geometrycoll), 1) == point
    assert (
        pygeoops.collection_extract(np.array(geometrycoll), PrimitiveType.POINT)
        == point
    )


@pytest.mark.parametrize("input_type", ["geoseries", "ndarray", "list"])
def test_collection_extract_geometries(input_type):
    """Test with several geometries as input and extracting only points."""
    # Prepare test data
    point = Point((0, 0))
    multipoint = MultiPoint([point, point])
    line = LineString([(0, 0), (0, 1)])
    poly1 = shapely.box(0, 0, 1, 1)
    poly2 = shapely.box(2, 0, 3, 1)
    poly3 = shapely.box(4, 0, 5, 1)
    multipoly = MultiPolygon([poly2, poly3])
    geometrycoll = GeometryCollection([point, line, poly1, multipoly])
    input = [point, multipoint, line, poly1, multipoly, geometrycoll]
    start_idx = 0
    if input_type == "geoseries":
        # For geoseries, also check if the indexers are retained!
        start_idx = 5
        input = gpd.GeoSeries(
            input, index=[index + start_idx for index in range(len(input))]
        )
    elif input_type == "ndarray":
        input = np.array(input)

    # Run test
    # Shallow snapshot: geometries are immutable, so element identity is
    # sufficient to detect the input being written to.
    before = list(input)
    result = pygeoops.collection_extract(input, primitivetype=1)

    # Check result
    assert result is not None
    if input_type == "geoseries":
        assert isinstance(result, gpd.GeoSeries)
    else:
        assert isinstance(result, np.ndarray)
    assert len(result) == len(input)
    assert result[start_idx] == point
    assert result[start_idx + 1] == multipoint
    # No points in these geometries -> empty point geometry: atomic input gives an
    # empty atomic geometry, multi input an empty multitype
    assert result[start_idx + 2] == Point()
    assert result[start_idx + 3] == Point()
    assert result[start_idx + 4] == MultiPoint()
    assert result[start_idx + 5] == point

    # The input must not be modified
    after = list(input)
    assert len(after) == len(before)
    for b, a in zip(before, after, strict=True):
        assert a is b


def test_collection_extract_geometries_primitivetypes():
    """Extract different primitive types from GeometryCollections."""
    # Prepare test data
    point = Point((0, 0))
    line = LineString([(0, 0), (0, 1)])
    poly1 = shapely.box(0, 0, 1, 1)
    poly2 = shapely.box(2, 0, 3, 1)
    poly3 = shapely.box(4, 0, 5, 1)
    multipoly = MultiPolygon([poly2, poly3])
    geometrycoll = GeometryCollection([point, line, poly1, multipoly])
    input = [geometrycoll] * 4
    primitivetypes = [0, 1, 2, 3]

    # Run test
    result = pygeoops.collection_extract(input, primitivetype=primitivetypes)

    # Check result
    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result[0] == geometrycoll
    assert result[1] == point
    assert result[2] == line
    # Multipart parts are flattened and merged into a single multigeometry.
    assert result[3] == MultiPolygon([poly1, poly2, poly3])
    assert result[3] == pygeoops.collection_extract(geometrycoll, 3)


def test_collection_extract_invalid_params():
    """Test collection_extract with invalid parameters."""
    with pytest.raises(ValueError, match="Invalid value for primitivetype: 5"):
        pygeoops.collection_extract(Point((0, 0)), primitivetype=5)
    with pytest.raises(ValueError, match="Invalid value for primitivetype: -5"):
        pygeoops.collection_extract(Point((0, 0)), primitivetype=-5)
    with pytest.raises(ValueError, match="Invalid value for primitivetype: None"):
        pygeoops.collection_extract(Point((0, 0)), primitivetype=None)
    with pytest.raises(ValueError, match="Invalid type for primitivetype"):
        pygeoops.collection_extract(Point((0, 0)), primitivetype="invalid")
    # bool is a subclass of int, but is not a valid primitivetype
    with pytest.raises(ValueError, match="Invalid type for primitivetype"):
        pygeoops.collection_extract(Point((0, 0)), primitivetype=True)
    with pytest.raises(ValueError, match="Invalid type for primitivetype"):
        pygeoops.collection_extract(Point((0, 0)), primitivetype=False)

    # Test lists of different length for geometries vs. primitivetypes
    with pytest.raises(
        ValueError,
        match="geometry and primitivetype are arraylike, so len must be equal",
    ):
        pygeoops.collection_extract([Point((0, 0))], primitivetype=[1, 2])
    with pytest.raises(
        ValueError, match="single geometry passed, but primitivetype is arraylike"
    ):
        pygeoops.collection_extract(Point((0, 0)), primitivetype=[1, 2])


@pytest.mark.parametrize(
    "collection_poly, expected_result",
    [
        # Adjacent polygons: result stays a GeometryCollection, because a multipolygon
        # where outer rings have a common border is not valid
        (
            GeometryCollection(TOUCHING_POLYGONS),
            GeometryCollection(TOUCHING_POLYGONS),
        ),
        # Disjoint polygons: result is a MultiPolygon
        (
            GeometryCollection([shapely.box(0, 0, 4, 5), BOX5_10]),
            MultiPolygon([shapely.box(0, 0, 4, 5), BOX5_10]),
        ),
    ],
    ids=["adjacent", "disjoint"],
)
def test_collection_extract_polygons(collection_poly, expected_result):
    """Test collection_extract for polygons."""
    # Extract polygons
    result = pygeoops.collection_extract(collection_poly, primitivetype=3)

    assert result == expected_result

    # Same check with arraylike input: a GeometryCollection result must be kept
    # per row (not replaced by an empty geometry), and None inputs stay None.
    result = pygeoops.collection_extract(
        np.array([collection_poly, None], dtype=object), primitivetype=3
    )
    assert isinstance(result, np.ndarray)
    assert result[0] == expected_result
    assert result[1] is None

    # Also when the collection yielding the result is nested.
    nested = GeometryCollection([collection_poly])
    result = pygeoops.collection_extract(
        np.array([nested], dtype=object), primitivetype=3
    )
    assert isinstance(result, np.ndarray)
    assert result[0] == expected_result


@pytest.mark.parametrize(
    "parts",
    [
        # Touching polygons: merging them creates an invalid MultiPolygon
        TOUCHING_POLYGONS,
        # Contains a degenerate polygon that collapses to a line during
        # make_valid. The line should be removed from the output.
        list(MULTIPOLY_INVALID_1_COLLAPSING_LINE.geoms),
    ],
    ids=["adjacent", "collapsing"],
)
@pytest.mark.parametrize(
    "on_invalid, expected_type",
    [
        ("geometrycollection", GeometryCollection),
        ("keep", MultiPolygon),
        # Both make_valid options are routed through collection_extract(
        # primitivetype=3), so the output is always polygon-only
        ("make_valid_linework", (Polygon, MultiPolygon)),
        ("make_valid_structure", (Polygon, MultiPolygon)),
    ],
    ids=["geometrycollection", "keep", "make_valid_linework", "make_valid_structure"],
)
def test_collection_extract_on_invalid(on_invalid, expected_type, parts):
    """Test the on_invalid parameter of collection_extract with invalid results."""
    if on_invalid == "make_valid_structure" and not SHAPELY_GTE_2_1_0:
        pytest.skip("make_valid_structure requires shapely >= 2.1")

    result = pygeoops.collection_extract(
        GeometryCollection(parts), primitivetype=3, on_invalid=on_invalid
    )

    assert isinstance(result, BaseGeometry)
    assert isinstance(result, expected_type)
    if on_invalid.startswith("make_valid"):
        assert result.is_valid


def test_collection_extract_on_invalid_raise():
    """Test that on_invalid='raise' raises ValueError for adjacent polygons."""
    with pytest.raises(ValueError, match="Invalid MultiPolygon"):
        pygeoops.collection_extract(
            GeometryCollection(TOUCHING_POLYGONS), primitivetype=3, on_invalid="raise"
        )


def test_collection_extract_on_invalid_warn():
    """Test that on_invalid='warn' issues a warning and returns the invalid geometry."""
    collection = GeometryCollection(TOUCHING_POLYGONS)
    with pytest.warns(UserWarning, match="Invalid MultiPolygon") as record:
        result = pygeoops.collection_extract(
            collection, primitivetype=3, on_invalid="warn"
        )
    assert isinstance(result, MultiPolygon)
    assert not result.is_valid
    # The warning must point at the caller, not at pygeoops internals
    assert record.list[0].filename.endswith("test_general.py")

    # Same for the arraylike input path, which adds more stack frames
    with pytest.warns(UserWarning, match="Invalid MultiPolygon") as record:
        pygeoops.collection_extract(
            np.array([collection], dtype=object), primitivetype=3, on_invalid="warn"
        )
    assert record.list[0].filename.endswith("test_general.py")

    # Same for a nested geometrycollection, which adds even more stack frames
    nested = GeometryCollection([GeometryCollection(TOUCHING_POLYGONS)])
    with pytest.warns(UserWarning, match="Invalid MultiPolygon") as record:
        pygeoops.collection_extract(nested, primitivetype=3, on_invalid="warn")
    assert record.list[0].filename.endswith("test_general.py")


def test_collection_extract_on_invalid_invalid_value():
    """Test that an invalid on_invalid value raises ValueError."""
    with pytest.raises(ValueError, match="Invalid value for on_invalid"):
        pygeoops.collection_extract(
            GeometryCollection(TOUCHING_POLYGONS),
            primitivetype=3,
            on_invalid=cast("Any", "invalid_value"),
        )

    # The value must be validated even when no MultiPolygon is created
    with pytest.raises(ValueError, match="Invalid value for on_invalid"):
        pygeoops.collection_extract(
            Point(0, 0), 1, on_invalid=cast("Any", "invalid_value")
        )
    with pytest.raises(ValueError, match="Invalid value for on_invalid"):
        pygeoops.collection_extract(
            np.array([Point(0, 0)]), 1, on_invalid=cast("Any", "invalid_value")
        )
    with pytest.raises(ValueError, match="Invalid value for on_invalid"):
        pygeoops.collection_extract(
            [Point(0, 0)],
            primitivetype=[1],
            on_invalid=cast("Any", "invalid_value"),
        )


@pytest.mark.parametrize(
    "parts",
    [
        # Touching polygons: merging them creates an invalid MultiPolygon
        TOUCHING_POLYGONS,
        # Contains a degenerate polygon that collapses to a line during
        # make_valid. The line should be removed from the output.
        list(MULTIPOLY_INVALID_1_COLLAPSING_LINE.geoms),
    ],
    ids=["adjacent", "collapsing"],
)
@pytest.mark.parametrize(
    "on_invalid, expected_type",
    [
        ("geometrycollection", GeometryCollection),
        ("keep", MultiPolygon),
        # Both make_valid options are routed through collection_extract(
        # primitivetype=3), so the output is always polygon-only
        ("make_valid_linework", (Polygon, MultiPolygon)),
        ("make_valid_structure", (Polygon, MultiPolygon)),
    ],
    ids=["geometrycollection", "keep", "make_valid_linework", "make_valid_structure"],
)
def test_collect_on_invalid(on_invalid, expected_type, parts):
    """Test the on_invalid parameter of collect with invalid results."""
    if on_invalid == "make_valid_structure" and not SHAPELY_GTE_2_1_0:
        pytest.skip("make_valid_structure requires shapely >= 2.1")

    result = pygeoops.collect(parts, on_invalid=on_invalid)

    assert result is not None
    assert isinstance(result, expected_type)
    if on_invalid.startswith("make_valid"):
        assert result.is_valid


def test_collect_on_invalid_raise():
    """Test that on_invalid='raise' raises ValueError for adjacent polygons."""
    with pytest.raises(ValueError, match="Invalid MultiPolygon"):
        pygeoops.collect(TOUCHING_POLYGONS, on_invalid="raise")


def test_collect_on_invalid_warn():
    """Test that on_invalid='warn' issues a warning and returns the invalid geometry."""
    with pytest.warns(UserWarning, match="Invalid MultiPolygon") as record:
        result = pygeoops.collect(TOUCHING_POLYGONS, on_invalid="warn")
    assert isinstance(result, MultiPolygon)
    assert not result.is_valid
    # The warning must point at the caller, not at pygeoops internals
    assert record.list[0].filename.endswith("test_general.py")


def test_collect_on_invalid_invalid_value():
    """Test that an invalid on_invalid value raises ValueError, also when no
    MultiPolygon is created."""
    with pytest.raises(ValueError, match="Invalid value for on_invalid"):
        pygeoops.collect(TOUCHING_POLYGONS, on_invalid=cast("Any", "invalid_value"))
    with pytest.raises(ValueError, match="Invalid value for on_invalid"):
        pygeoops.collect(
            [Point(0, 0), Point(1, 1)], on_invalid=cast("Any", "invalid_value")
        )


@pytest.mark.parametrize(
    "on_invalid",
    [
        "geometrycollection",
        "keep",
        "make_valid_linework",
        "make_valid_structure",
        "warn",
    ],
)
def test_collect_on_invalid_valid_input(on_invalid):
    """Test that on_invalid has no effect when the result is valid."""
    if on_invalid == "make_valid_structure" and not SHAPELY_GTE_2_1_0:
        pytest.skip("make_valid_structure requires shapely >= 2.1")

    box0_4 = shapely.box(0, 0, 4, 5)
    box5_10 = shapely.box(5, 0, 10, 5)  # disjoint from box0_4

    result = pygeoops.collect([box0_4, box5_10], on_invalid=on_invalid)
    assert isinstance(result, MultiPolygon)
    assert result.is_valid


@pytest.mark.skipif(
    SHAPELY_GTE_2_1_0,
    reason="only relevant on shapely < 2.1",
)
def test_make_valid_structure_requires_shapely_2_1():
    """make_valid_structure raises a clear error on shapely < 2.1."""
    with pytest.raises(ValueError, match=re.escape("requires shapely >= 2.1")):
        pygeoops.collect(TOUCHING_POLYGONS, on_invalid="make_valid_structure")

    # make_valid_linework should still work (falls back to no-method call)
    result = pygeoops.collect(TOUCHING_POLYGONS, on_invalid="make_valid_linework")
    assert isinstance(result, (Polygon, MultiPolygon))


def test_collection_extract_multi_consistency():
    """Single geometry input and arraylike rows must give the same result."""
    poly_a = shapely.box(0, 0, 10, 10)
    poly_b = shapely.box(10, 0, 20, 10)  # touches poly_a
    poly_c = shapely.box(30, 0, 40, 10)
    inputs = [
        (MultiPolygon([poly_a, poly_c]), 3),  # valid
        (MultiPolygon([poly_a, poly_b]), 3),  # invalid: touching rings
        (MultiPolygon(), 3),  # empty
        (MultiPoint([(0, 0), (1, 1)]), 1),  # valid
        (MultiPoint(), 1),  # empty
        (MultiLineString([[(0, 0), (1, 1)]]), 2),  # valid
        (MultiLineString(), 2),  # empty
        (MultiPolygon([poly_a, poly_c]), 1),  # wrong type
    ]
    for geometry, primitivetype in inputs:
        single = pygeoops.collection_extract(geometry, primitivetype)
        result = pygeoops.collection_extract(
            np.array([geometry], dtype=object), primitivetype
        )
        assert isinstance(result, np.ndarray)
        assert result[0] == single


def test_empty():
    """Test pygeoops.empty with various geometry types."""
    assert pygeoops.empty(None) is None
    assert pygeoops.empty(1) == Point()
    assert pygeoops.empty(2) == LineString()
    assert pygeoops.empty(3) == Polygon()
    assert pygeoops.empty(4) == MultiPoint()
    assert pygeoops.empty(5) == MultiLineString()
    assert pygeoops.empty(6) == MultiPolygon()
    assert pygeoops.empty(7) == GeometryCollection()

    # Special case: shapely.Geometry() does not exist, so also collection
    assert pygeoops.empty(0) == GeometryCollection()

    with pytest.raises(ValueError, match="-2 is not a valid GeometryType"):
        pygeoops.empty(-2)


@pytest.mark.filterwarnings("ignore:Deprecated")
def test_explode():
    """Test pygeoops.explode with various geometry types."""
    # Test dealing with None/empty input
    # ----------------------------------
    assert pygeoops.explode(None) is None

    # Test dealing with empty input
    result = pygeoops.explode(Polygon())
    assert result is not None
    assert result.tolist() == [Polygon()]

    # Test dealing with points
    # ------------------------
    point = Point((0, 0))
    multipoint = MultiPoint([point, point])
    result = pygeoops.explode(point)
    assert result is not None
    assert result.tolist() == [point]
    result = pygeoops.explode(multipoint)
    assert result is not None
    assert result.tolist() == [point, point]

    # Test dealing with linestrings
    # -----------------------------
    line = LineString([(0, 0), (0, 1)])
    multiline = MultiLineString([line, line])
    result = pygeoops.explode(line)
    assert result is not None
    assert result.tolist() == [line]
    result = pygeoops.explode(multiline)
    assert result is not None
    assert result.tolist() == [line, line]

    # Test dealing with Polygons
    # --------------------------
    poly = Polygon([(0, 0), (0, 1), (0, 0)])
    multipoly = MultiPolygon([poly, poly])
    result = pygeoops.explode(poly)
    assert result is not None
    assert result.tolist() == [poly]
    result = pygeoops.explode(multipoly)
    assert result is not None
    assert result.tolist() == [poly, poly]

    # Test geometrycollection
    # -----------------------
    geometrycoll = GeometryCollection([point, line, poly])
    result = pygeoops.explode(geometrycoll)
    assert result is not None
    assert result.tolist() == [point, line, poly]


@pytest.mark.parametrize(
    "geometry, expected",
    [
        (None, "None"),
        (Point((0, 0)), "POINT(0.0 0.0)"),
        (MultiPoint([(0, 0), (1, 1)]), "MULTIPOINT(0.0 0.0, ...)"),
        (MultiPoint([(0, 0)]), "MULTIPOINT(0.0 0.0)"),
        (LineString([(0, 0), (0, 1)]), "LINESTRING(0.0 0.0, ...)"),
        (MultiLineString([[(0, 0), (0, 1)]]), "MULTILINESTRING((0.0 0.0, ...)"),
        (Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]), "POLYGON(0.0 0.0, ...)"),
        (
            MultiPolygon([Polygon([(0.01, 0.0), (0.02, 0.0), (0.02, 0.01)])]),
            "MULTIPOLYGON((0.01 0.0, ...)",
        ),
        (
            GeometryCollection([Point((0, 0))]),
            "GEOMETRYCOLLECTION(POINT(0.0 0.0))",
        ),
        (
            GeometryCollection([Point((0, 0)), Point((1, 1))]),
            "GEOMETRYCOLLECTION(POINT(0.0 0.0), ...)",
        ),
        (
            GeometryCollection([Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)])]),
            "GEOMETRYCOLLECTION(POLYGON(0.0 0.0, ...)",
        ),
        (
            GeometryCollection(
                [GeometryCollection([MultiLineString([[(0, 0), (0, 1)]])])]
            ),
            "GEOMETRYCOLLECTION(GEOMETRYCOLLECTION(MULTILINESTRING((0.0 0.0, ...)",
        ),
    ],
)
def test_format_short(geometry, expected):
    """Test the format_short function."""
    # Test with None input
    assert pygeoops.format_short(geometry) == expected


def test_get_parts_recursive():
    """Test pygeoops.get_parts_recursive with various geometry types."""
    # Test None input
    assert pygeoops.get_parts_recursive(None) is None

    # Test empty input
    assert pygeoops.get_parts_recursive(Polygon()).tolist() == [Polygon()]

    # Test simple geometries
    point = Point((0, 0))
    line = LineString([(0, 0), (0, 1)])
    poly = shapely.box(0, 0, 1, 1)
    assert pygeoops.get_parts_recursive(point) == [point]
    assert pygeoops.get_parts_recursive(line) == [line]
    assert pygeoops.get_parts_recursive(poly) == [poly]

    # Test multi geometries
    multipoint = MultiPoint([point, point])
    multiline = MultiLineString([line, line])
    multipoly = MultiPolygon([poly, poly])
    assert pygeoops.get_parts_recursive(multipoint).tolist() == [point, point]
    assert pygeoops.get_parts_recursive(multiline).tolist() == [line, line]
    assert pygeoops.get_parts_recursive(multipoly).tolist() == [poly, poly]

    # Test geometrycollection
    geometrycoll = GeometryCollection([point, line, poly])
    assert pygeoops.get_parts_recursive(geometrycoll).tolist() == [point, line, poly]

    # Test deeper nested geometrycollection
    deep_geometrycoll = GeometryCollection(
        [GeometryCollection([multipoint, multiline]), multipoly]
    )
    expected_parts = [point, point, line, line, poly, poly]
    assert pygeoops.get_parts_recursive(deep_geometrycoll).tolist() == expected_parts


@pytest.mark.parametrize(
    "test_id, input, expected_id",
    [
        (1, Point(), 1),
        (2, GeometryCollection(), 0),
        (3, np.array(Point()), 1),
        (4, np.array(GeometryCollection()), 0),
        (5, None, 0),
    ],
)
def test_get_primitivetype_id(test_id, input, expected_id):
    """Test pygeoops.get_primitivetype_id with various inputs."""
    # Test for one geometry
    assert pygeoops.get_primitivetype_id(input) == expected_id


def test_get_primitivetype_ids():
    """Test get_primitivetype_ids with a list of various geometry types."""
    # Test with list of all different types
    input = [
        Point(),
        MultiPoint(),
        LineString(),
        MultiLineString(),
        Polygon(),
        MultiPolygon(),
        GeometryCollection(),
    ]
    expected = [1, 1, 2, 2, 3, 3, 0]

    result = pygeoops.get_primitivetype_id(input)
    assert isinstance(result, np.ndarray)
    assert result.tolist() == expected


@pytest.mark.parametrize(
    "test_id, input, expected",
    [
        (1, 1, False),
        (2, [1], True),
        (3, np.array(1), True),
        (4, np.array([1, 2]), True),
        (5, "abc", False),
        (6, ["abc", "def"], True),
    ],
)
def test_is_iterable_arraylike(test_id, input, expected):
    assert pygeoops._general._is_arraylike(input) is expected


@pytest.mark.parametrize("only_if_invalid", [True, False])
@pytest.mark.parametrize(
    "geometry, keep_collapsed, exp_geometrytype",
    [
        (MULTIPOLY_INVALID_1_COLLAPSING_LINE, True, GeometryCollection),
        (MULTIPOLY_INVALID_1_COLLAPSING_LINE, False, MultiPolygon),
        (
            np.array(MULTIPOLY_INVALID_1_COLLAPSING_LINE),
            True,
            GeometryCollection,
        ),
        (np.array(MULTIPOLY_INVALID_1_COLLAPSING_LINE), False, MultiPolygon),
        (None, False, None),
        (np.array(None), True, None),
        (shapely.box(0, 0, 5, 5), False, Polygon),
        (np.array(shapely.box(0, 0, 5, 5)), True, Polygon),
        (Polygon(), True, Polygon),
        (Polygon(), False, Polygon),
    ],
)
def test_makevalid_keep_collapsed(
    geometry, keep_collapsed, only_if_invalid, exp_geometrytype
):
    # Test
    result = pygeoops.make_valid(
        geometry, keep_collapsed=keep_collapsed, only_if_invalid=only_if_invalid
    )

    # Check result
    if exp_geometrytype is None:
        assert result is None
    else:
        assert result is not None
        assert isinstance(result, exp_geometrytype)


@pytest.mark.parametrize("input_type", ["geoseries", "ndarray", "list"])
@pytest.mark.parametrize("only_if_invalid", [True, False])
@pytest.mark.parametrize(
    "input, keep_collapsed, exp_geometrytype",
    [
        (
            [
                MULTIPOLY_INVALID_1_COLLAPSING_LINE,
                LINESTRING_INVALID_2_COLLAPSING_POINT,
            ],
            True,
            [GeometryCollection, GeometryCollection],
        ),
        (
            [
                MULTIPOLY_INVALID_1_COLLAPSING_LINE,
                LINESTRING_INVALID_2_COLLAPSING_POINT,
            ],
            False,
            [MultiPolygon, LineString],
        ),
        (
            [
                shapely.box(0, 0, 1, 1),
                shapely.box(5, 0, 6, 1),
            ],
            False,
            [Polygon, Polygon],
        ),
        (
            [None, shapely.box(0, 0, 1, 1), Polygon()],
            True,
            [None, Polygon, Polygon],
        ),
    ],
)
def test_makevalid_multi(
    input, input_type, keep_collapsed, only_if_invalid, exp_geometrytype
):
    # Prepare test data
    start_idx = 0
    if input_type == "list":
        pass
    elif input_type == "geoseries":
        # For geoseries, also check if the indexers are retained!
        start_idx = 5
        input = gpd.GeoSeries(
            input,
            index=[index + start_idx for index in range(len(input))],
        )
    elif input_type == "ndarray":
        input = np.array(input)
    else:
        raise ValueError(f"unsupported input_type: {input_type}")

    result = pygeoops.make_valid(
        input, keep_collapsed=keep_collapsed, only_if_invalid=only_if_invalid
    )

    # Check result
    assert result is not None

    if input_type == "geoseries":
        assert isinstance(result, gpd.GeoSeries)
    elif input_type:
        assert isinstance(result, np.ndarray)
    assert len(result) == len(input)
    for idx in range(len(input)):
        if exp_geometrytype[idx] is None:
            assert result[idx + start_idx] is None
        else:
            assert isinstance(result[idx + start_idx], exp_geometrytype[idx])


def test_remove_inner_rings():
    # Test with None input
    assert pygeoops.remove_inner_rings(None, min_area_to_keep=1, crs=None) is None

    # Test with empty input
    assert (
        pygeoops.remove_inner_rings(Polygon(), min_area_to_keep=1, crs=None)
        == Polygon()
    )

    # Apply to single Polygon, with area tolerance smaller than holes
    polygon_removerings_withholes = Polygon(
        shell=[(0, 0), (0, 10), (1, 10), (10, 10), (10, 0), (0, 0)],
        holes=[
            [(2, 2), (2, 4), (4, 4), (4, 2), (2, 2)],
            [(5, 5), (5, 6), (7, 6), (7, 5), (5, 5)],
        ],
    )
    poly_result = pygeoops.remove_inner_rings(
        polygon_removerings_withholes, min_area_to_keep=1, crs=None
    )
    assert isinstance(poly_result, Polygon)
    assert len(poly_result.interiors) == 2

    # Apply to single Polygon, with area tolerance smaller than holes and passed as a
    # 0 dimension ndarray
    poly_result = pygeoops.remove_inner_rings(
        np.array(polygon_removerings_withholes),
        min_area_to_keep=1,
        crs=None,
    )
    assert isinstance(poly_result, Polygon)
    assert len(poly_result.interiors) == 2

    # Apply to single Polygon, with area tolerance between
    # smallest hole (= 2m²) and largest (= 4m²)
    poly_result = pygeoops.remove_inner_rings(
        polygon_removerings_withholes, min_area_to_keep=3, crs="epsg:31370"
    )
    assert isinstance(poly_result, Polygon)
    assert len(poly_result.interiors) == 1

    # Apply to single polygon and remove all holes
    poly_result = pygeoops.remove_inner_rings(
        polygon_removerings_withholes, min_area_to_keep=0, crs=None
    )
    assert isinstance(poly_result, Polygon)
    assert len(poly_result.interiors) == 0
    polygon_removerings_noholes = Polygon(
        shell=[(100, 100), (100, 110), (110, 110), (110, 100), (100, 100)]
    )
    poly_result = pygeoops.remove_inner_rings(
        polygon_removerings_noholes, min_area_to_keep=0, crs=None
    )
    assert isinstance(poly_result, Polygon)
    assert len(poly_result.interiors) == 0

    # Apply to MultiPolygon, with area tolerance between
    # smallest hole (= 2m²) and largest (= 4m²)
    multipoly_removerings = MultiPolygon(
        [polygon_removerings_withholes, polygon_removerings_noholes]
    )
    poly_result = pygeoops.remove_inner_rings(
        multipoly_removerings, min_area_to_keep=3, crs=None
    )
    assert isinstance(poly_result, MultiPolygon)
    interiors = poly_result.geoms[0].interiors
    assert len(interiors) == 1


def test_remove_inner_rings_invalid_input():
    with pytest.raises(ValueError, match="remove_inner_rings impossible on LineString"):
        # Intentionally invalid input: a LineString is not a (multi)polygon
        pygeoops.remove_inner_rings(
            cast("Any", LineString([(0, 0), (0, 1)])), min_area_to_keep=1, crs=None
        )


def test_subdivide():
    # Test None and invalid input
    assert pygeoops.subdivide(None) is None
    with pytest.raises(ValueError, match="geometry should be a shapely geometry"):
        pygeoops.subdivide(cast("Any", [Polygon(), Polygon()]))

    # Prepare a complex polygon to test with
    poly_size = 1000
    poly_distance = 50
    lines = []
    for off in range(0, poly_size, poly_distance):
        lines.append(LineString([(off, 0), (off, poly_size)]))
        lines.append(LineString([(0, off), (poly_size, off)]))

    poly_complex = shapely.unary_union(MultiLineString(lines).buffer(2))
    assert len(shapely.get_parts(poly_complex)) == 1
    num_coordinates = shapely.get_num_coordinates(poly_complex)
    # Exact coordinate count can vary slightly between GEOS versions
    assert abs(num_coordinates - 3258) <= 10

    # Test with complex polygon, it should be subdivided!
    num_coords_max = 1000
    poly_divided = pygeoops.subdivide(poly_complex, num_coords_max)
    assert isinstance(poly_divided, np.ndarray)
    assert len(poly_divided) == 4

    # Test with complex polygon passed on as 0 dim ndarray, it should be subdivided!
    poly_divided = pygeoops.subdivide(np.array(poly_complex), num_coords_max)
    assert isinstance(poly_divided, np.ndarray)
    assert len(poly_divided) == 4

    # Test with complex polygon, but num_coords_max = 0 -> not subdivided!
    poly_divided = pygeoops.subdivide(poly_complex, 0)
    assert isinstance(poly_divided, np.ndarray)
    assert len(poly_divided) == 1

    # Test with standard polygon, should not be subdivided
    poly_simple = Polygon([(0, 0), (50, 0), (50, 50), (0, 50), (0, 0)])
    num_coords_max = 1000
    poly_divided = pygeoops.subdivide(poly_simple, num_coords_max)
    assert isinstance(poly_divided, np.ndarray)
    assert len(poly_divided) == 1

    # Test with empty input geometry
    poly_divided = pygeoops.subdivide(Polygon())
    assert isinstance(poly_divided, np.ndarray)
    assert len(poly_divided) == 1
    assert poly_divided[0].is_empty

    # Regression test: grid cells that only touch the input can yield non-polygon
    # intersection results. These must be filtered out, not returned as None (as
    # shapely.is_empty(None) is False, a None would survive the empty-filter).
    poly_triangle = Polygon([(0, 0), (10, 0), (0, 10), (0, 0)])
    poly_divided = pygeoops.subdivide(poly_triangle, num_coords_max=1)
    assert isinstance(poly_divided, np.ndarray)
    assert len(poly_divided) == 3
    assert all(geom is not None for geom in poly_divided)
    assert all(not geom.is_empty for geom in poly_divided)


def test_collection_extract_single_edge_cases():
    """Test _collection_extract_single edge cases: None input and 0-dim ndarray."""
    # None input returns None
    assert pygeoops._general._collection_extract_single(None, 1) is None

    # 0-dim ndarray raises an error
    point = Point((0, 0))
    with pytest.raises(
        ValueError, match="input geometry is a 1-element ndarray, extract it using"
    ):
        pygeoops._general._collection_extract_single(cast("Any", np.array(point)), 2)


@pytest.mark.parametrize(
    "primitivetype_id, geometries, expected_type, expected_count",
    [
        (
            1,
            [Point((0, 0)), Point((1, 1)), Point((2, 2)), LineString([(0, 0), (0, 1)])],
            MultiPoint,
            3,
        ),
        (
            2,
            [
                LineString([(0, 0), (0, 1)]),
                LineString([(1, 1), (1, 2)]),
                LineString([(2, 2), (2, 3)]),
                Point((0, 0)),
            ],
            MultiLineString,
            3,
        ),
    ],
)
def test_collection_extract_collection_multiple_parts(
    primitivetype_id, geometries, expected_type, expected_count
):
    """Test extracting multiple parts of the same type from a GeometryCollection.

    Multiple points/linestrings should be merged into a single
    MultiPoint/MultiLineString.
    """
    coll = GeometryCollection(geometries)
    result = pygeoops.collection_extract(coll, primitivetype_id)
    assert isinstance(result, expected_type)
    assert len(result.geoms) == expected_count


def test_remove_inner_rings_with_geographic_crs():
    """Test remove_inner_rings with a geographic CRS.

    Uses geod for area calculation.
    """
    polygon_with_hole = Polygon(
        shell=[(0, 0), (0, 10), (10, 10), (10, 0), (0, 0)],
        holes=[[(2, 2), (2, 4), (4, 4), (4, 2), (2, 2)]],
    )
    # Use a geographic CRS (EPSG:4326) which is not projected
    result = pygeoops.remove_inner_rings(
        polygon_with_hole, min_area_to_keep=1, crs="epsg:4326"
    )
    assert isinstance(result, Polygon)
    # The hole should be kept or removed based on geodetic area calculation
    assert len(result.interiors) <= 1
