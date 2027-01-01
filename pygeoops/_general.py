import copy
import math
import sys
import warnings
from collections.abc import Iterable
from typing import Any, Literal, get_args

import numpy as np
import pyproj
import shapely
from geopandas import GeoSeries
from numpy.typing import ArrayLike, NDArray
from shapely.geometry.base import BaseGeometry, BaseMultipartGeometry

import pygeoops
from pygeoops._compat import SHAPELY_GTE_2_1_0
from pygeoops._types import GeometryType, PrimitiveType, ZeroDimGeometryArray

# Policy for handling invalid geometries that can be created when merging polygons
# into a MultiPolygon (touching/overlapping rings make a MultiPolygon invalid).
OnInvalidType = Literal[
    "raise",
    "warn",
    "keep",
    "geometrycollection",
    "make_valid_linework",
    "make_valid_structure",
]


def _validate_on_invalid(on_invalid: str) -> None:
    """Raise ValueError if on_invalid is not a supported policy."""
    if on_invalid not in get_args(OnInvalidType):
        raise ValueError(f"Invalid value for on_invalid: {on_invalid}")


def _external_stacklevel() -> int:
    """Return the stacklevel attributing a warning to the first frame outside pygeoops.

    The number of frames between the warning and the caller depends on the call
    path (collect vs collection_extract, single vs arraylike input, nested
    geometrycollections), so a fixed stacklevel cannot point at the caller on all
    paths. Walk the stack instead. Must be called from the frame that calls
    warnings.warn.
    """
    frame = sys._getframe(1)
    stacklevel = 1
    while frame is not None:
        module_name = frame.f_globals.get("__name__", "")
        if not (module_name == "pygeoops" or module_name.startswith("pygeoops.")):
            break
        frame = frame.f_back
        stacklevel += 1
    return stacklevel


def collect(
    geometries, on_invalid: OnInvalidType = "geometrycollection"
) -> BaseGeometry | None:
    """Collects a list of geometries to one (multi)geometry.

    Remarks:

      - Elements in the list that are None or empty geometries are dropped.
      - If the list contains only Polygon's, returns a MultiPolygon.
      - Linear Rings are treated as LineStrings.
      - If the list contains different types (and Multipolygon != Polygon!), returns a
        GeometryCollection.
      - If multiple polygons are extracted and they are adjacent or overlapping, the
        resulting MultiPolygon would be invalid. The `on_invalid` parameter
        determines what is returned in that case.
      - `on_invalid` only applies to MultiPolygons created by merging parts; input
        geometries are returned as-is, even when invalid.

    Args:
        geometries: Geometry or arraylike.
        on_invalid: How to handle invalid geometries that can be created when merging
            polygons into a MultiPolygon (touching/overlapping rings make a
            MultiPolygon invalid). One of:

              - "raise": Raise ValueError.
              - "warn": Issue warning and return invalid geometry.
              - "keep": Return invalid geometry as-is.
              - "geometrycollection": Return GeometryCollection of the parts (the
                default).
              - "make_valid_linework": Apply shapely.make_valid with method="linework".
              - "make_valid_structure": Apply shapely.make_valid with
                method="structure". Requires shapely >= 2.1.

            .. versionadded:: 0.7.0

    Raises:
        ValueError: Raises an exception if one of the input geometries is of an unknown
            type, if on_invalid has an unknown value, or if on_invalid is "raise" and
            an invalid MultiPolygon would be created.

    Returns:
        The result. For None input, the result is None. None is also returned if the
        list contains no geometry values at all (empty list or only None elements). If
        the list contains geometry values but all of them are empty, an empty geometry
        of the appropriate type is returned.
    """
    _validate_on_invalid(on_invalid)

    # If geometry_list is None or no list, just return itself
    if geometries is None:
        return None
    geometries = _extract_0dim_ndarray(geometries)
    if not hasattr(geometries, "__len__"):
        # A single geometry is returned as-is
        if not isinstance(geometries, BaseGeometry):
            raise ValueError(f"Invalid/unsupported geometry(type): {geometries}")
        return geometries

    # Drop None elements. If no geometry values remain at all, return None.
    geometries = [geom for geom in geometries if geom is not None]
    for geom in geometries:
        if not isinstance(geom, BaseGeometry):
            raise ValueError(f"Invalid/unsupported geometry(type): {geom}")
    if len(geometries) == 0:
        return None
    elif len(geometries) == 1:
        return geometries[0]

    # Shapely cannot create multi-geometries with empty members, so empty geometries
    # are dropped for the construction. If all geometry values were empty, return an
    # empty geometry of the type that would have been created.
    non_empty = [geom for geom in geometries if not geom.is_empty]
    if len(non_empty) == 0:
        return _detect_collection_type(geometries).empty
    elif len(non_empty) == 1:
        return non_empty[0]

    # Loop over all elements in the list, and determine the appropriate geometry
    # type to create
    result_collection_type = _detect_collection_type(non_empty)

    # Now we can create the collection
    if result_collection_type == GeometryType.MULTIPOINT:
        return shapely.MultiPoint(non_empty)
    elif result_collection_type == GeometryType.MULTILINESTRING:
        return shapely.MultiLineString(non_empty)
    elif result_collection_type == GeometryType.MULTIPOLYGON:
        # A multipolygon with touching rings is not valid, so the on_invalid policy
        # determines what is returned in that case.
        result = shapely.MultiPolygon(non_empty)
        return _validate_multipolygon(result, non_empty, on_invalid)

    elif result_collection_type == GeometryType.GEOMETRYCOLLECTION:
        return shapely.GeometryCollection(non_empty)
    else:
        # Unreachable: _detect_collection_type only returns handled types
        raise ValueError(  # pragma: no cover
            f"Unsupported geometry type: {result_collection_type}"
        )


def _detect_collection_type(geometries) -> GeometryType:
    """Determine the appropriate collection type for a list of geometries.

    Args:
        geometries: List of geometries, should contain at least one element.

    Returns:
        The collection type to use to collect the geometries.
    """
    result_collection_type = None
    for geom in geometries:
        if isinstance(geom, BaseMultipartGeometry):
            # If geom is a multitype, the result needs to be a GeometryCollection,
            # as this is the only type that can contain Multi-types.
            return GeometryType.GEOMETRYCOLLECTION

        if isinstance(geom, shapely.LinearRing):
            # LinearRing is a LineString subclass, but GeometryType has no
            # LINEARRING member, so map it to LINESTRING.
            geometrytype = GeometryType.LINESTRING
        else:
            geometrytype = GeometryType(geom.geom_type)
        if result_collection_type is None:
            # First element
            result_collection_type = geometrytype.to_multitype
        elif geometrytype.to_multitype == result_collection_type:
            # Same as the previous types encountered, so continue checking
            continue
        else:
            # Another type than current result_collection_type -> GeometryCollection
            return GeometryType.GEOMETRYCOLLECTION

    assert result_collection_type is not None
    return result_collection_type


def _extract_0dim_ndarray(geometry: Any) -> Any:
    # If the geometry is a 0 dimension ndarray, return it as simple geometry
    if isinstance(geometry, np.ndarray) and np.ndim(geometry) == 0:
        return geometry.item()

    return geometry


def _validate_multipolygon(
    result: shapely.MultiPolygon,
    parts: list[BaseGeometry],
    on_invalid: OnInvalidType,
) -> BaseGeometry:
    """Validate the polygon result and apply the on_invalid policy.

    Args:
        result: The MultiPolygon that was created, possibly invalid.
        parts: The original polygon parts that were merged into the MultiPolygon.
        on_invalid: The policy to apply when the MultiPolygon is invalid:

            - "raise": Raise a ValueError.
            - "warn": Issue a warning and return the invalid MultiPolygon.
            - "keep": Return the invalid MultiPolygon as-is.
            - "geometrycollection": Return a GeometryCollection of the parts.
            - "make_valid_linework": Apply shapely.make_valid with method="linework".
            - "make_valid_structure": Apply shapely.make_valid with method="structure".
              Requires shapely >= 2.1.

    Returns:
        The result geometry according to the on_invalid policy. If the MultiPolygon
        is valid, it is returned as-is regardless of the policy (except for "keep",
        which skips the validity check entirely).

    Raises:
        ValueError: If on_invalid is "raise" and the MultiPolygon is invalid, or if
            on_invalid has an unknown value.
    """
    # "keep" returns as-is without the expensive is_valid check.
    if on_invalid == "keep":
        return result

    if result.is_valid:
        return result

    if on_invalid == "geometrycollection":
        return shapely.GeometryCollection(parts)
    elif on_invalid == "make_valid_linework":
        # The "method" parameter requires shapely >= 2.1; before that make_valid
        # was always "linework", so calling without "method" is equivalent.
        if SHAPELY_GTE_2_1_0:
            validated = shapely.make_valid(result, method="linework")
        else:
            validated = shapely.make_valid(result)
        # Linework can return collapsed lower-dimensional parts (lines, points)
        # alongside the polygons, so extract only polygons.
        # on_invalid="keep" is used because make_valid output is already valid.
        extracted = collection_extract(validated, primitivetype=3, on_invalid="keep")
        assert isinstance(extracted, BaseGeometry)
        return extracted
    elif on_invalid == "make_valid_structure":
        if not SHAPELY_GTE_2_1_0:
            raise ValueError(
                "on_invalid='make_valid_structure' requires shapely >= 2.1. "
                f"Installed version: {shapely.__version__}. "
                "Use 'make_valid_linework' instead."
            )
        return shapely.make_valid(result, method="structure", keep_collapsed=False)
    elif on_invalid == "warn":
        warnings.warn(
            "Invalid MultiPolygon created (touching/overlapping rings), "
            "returning as-is. Use on_invalid to control this behaviour.",
            stacklevel=_external_stacklevel(),
        )
        return result
    elif on_invalid == "raise":
        raise ValueError(
            "Invalid MultiPolygon would be created (touching/overlapping rings). "
            "Use on_invalid to control this behaviour."
        )
    else:
        raise ValueError(f"Invalid value for on_invalid: {on_invalid}")


def collection_extract(
    geometry,
    primitivetype: int | PrimitiveType | ArrayLike,
    on_invalid: OnInvalidType = "geometrycollection",
) -> BaseGeometry | NDArray[np.object_] | GeoSeries | None:
    """Extracts the parts from the input that comply with the type specified.

    Remarks:

        - If multiple polygons are extracted and they are adjacent or overlapping, the
          resulting MultiPolygon would be invalid. The `on_invalid` parameter
          determines what is returned in that case.
        - `on_invalid` only applies to MultiPolygons created by merging parts; input
          geometries are returned as-is, even when invalid.
        - Empty parts within a geometrycollection are dropped before merging, like
          `collect` does.
        - Empty multipart geometries of a kept type are returned as-is.

    Args:
        geometry: Geometry or arraylike.
        primitivetype: The type of geometries to keep in the output. Either one or an
            arraylike of PrimitiveType or an int with one of the following values: 0:
            all, 1: points, 2: lines, 3: polygons.
        on_invalid: How to handle invalid geometries that can be created when merging
            polygons into a MultiPolygon (touching/overlapping rings make a
            MultiPolygon invalid). One of:

              - "raise": Raise ValueError.
              - "warn": Issue warning and return invalid geometry.
              - "keep": Return invalid geometry as-is.
              - "geometrycollection": Return GeometryCollection of the parts (the
                default).
              - "make_valid_linework": Apply shapely.make_valid with method="linework".
              - "make_valid_structure": Apply shapely.make_valid with
                method="structure". Requires shapely >= 2.1.

            .. versionadded:: 0.7.0

    Raises:
        ValueError: If geometry is an unsupported geometry type, (a) primitivetype is
            invalid, on_invalid has an unknown value, or on_invalid is "raise" and an
            invalid MultiPolygon would be created.

    Returns:
        Geometry or array of geometries containing only parts of the primitive type
        specified. If no parts of the requested type are found, an empty geometry of the
        requested type is returned: an empty atomic geometry for atomic input, an empty
        multitype for multi-type or collection input. For None input geometries, the
        result is also None.
    """
    _validate_on_invalid(on_invalid)

    if geometry is None:
        return None
    geometry = _extract_0dim_ndarray(geometry)

    def to_primitivetype_id(pri_type) -> int:
        if isinstance(pri_type, PrimitiveType):
            pri_type = pri_type.value
        elif isinstance(pri_type, bool):
            # bool is a subclass of int, but True/False are not valid primitivetypes
            raise ValueError(f"Invalid type for primitivetype: {type(pri_type)}")
        elif isinstance(pri_type, int | np.integer):
            if pri_type not in [0, 1, 2, 3]:
                raise ValueError(f"Invalid value for primitivetype: {pri_type}")
        elif pri_type is None:
            raise ValueError("Invalid value for primitivetype: None")
        else:
            raise ValueError(f"Invalid type for primitivetype: {type(pri_type)}")

        return pri_type

    # Single geometry.
    if not _is_arraylike(geometry):
        if _is_arraylike(primitivetype):
            raise ValueError("single geometry passed, but primitivetype is arraylike")

        primitivetype_id = to_primitivetype_id(primitivetype)
        # _collection_extract_single only returns None for None input, which is
        # already handled above. On no-match it returns an empty geometry of the
        # asked type: atomic for atomic input, multitype for multi/collection
        # input.
        return _collection_extract_single(
            geometry=geometry,
            primitivetype_id=primitivetype_id,
            on_invalid=on_invalid,
        )

    # Geometry is arraylike.
    if not _is_arraylike(primitivetype):
        # One primitivetype for all geometries.
        primitivetype_id = to_primitivetype_id(primitivetype)

        # If all geometry needs to be kept, return a copy of the input so the result
        # does not alias it and has the same return type as the other paths
        if primitivetype_id == 0:
            result = np.array(geometry)
            if isinstance(geometry, GeoSeries):
                result = GeoSeries(result, index=geometry.index, crs=geometry.crs)
            return result

        # Note: np.array already copies, so the input is not mutated below.
        result = np.array(geometry)
        input_types = shapely.get_type_id(result)
        # Remember which rows were None in the input: they stay None in the output.
        # Note: get_type_id returns -1 for None.
        input_is_none = input_types == -1

        # Extract the rows that are GeometryCollections
        is_collection = input_types == 7
        result[is_collection] = np.array(
            [
                _collection_extract_single(
                    geometry=geom,
                    primitivetype_id=primitivetype_id,
                    on_invalid=on_invalid,
                )
                for geom in result[is_collection]
            ]
        )

        # Rows without a result: None inputs stay None, other rows get an empty
        # geometry of the requested type: an empty atomic geometry for atomic
        # input, an empty multitype for multi-type or collection input.
        # Non-collection rows of a wrong type were never extracted, so they have
        # no result. Collection rows were extracted above and already got their
        # result or empty geometry from _collection_extract_single; only a None
        # extraction result counts as "no result" for them.
        no_result = ~_kept_types_mask(input_types, primitivetype_id)
        no_result[is_collection] = shapely.is_missing(result[is_collection])
        no_result &= ~input_is_none
        if no_result.any():
            # Type ids 4-7 are the multi-type geometries and geometrycollections.
            is_multi_input = (input_types >= 4) & (input_types <= 7)
            result[no_result & ~is_multi_input] = empty(primitivetype_id)
            result[no_result & is_multi_input] = PrimitiveType(
                primitivetype_id
            ).to_multitype.empty

    else:
        # Arraylike primitivetype: extract the primitivetype specified for each
        # geometry individually.
        assert isinstance(primitivetype, Iterable)
        primitivetype_ids = [
            to_primitivetype_id(pri_type) for pri_type in primitivetype
        ]
        if len(primitivetype_ids) != len(geometry):
            raise ValueError(
                "geometry and primitivetype are arraylike, so len must be equal"
            )

        # Every row is extracted individually, so each row gets its own empty
        # geometry of the asked type on no-match (atomic for atomic input,
        # multitype for multi/collection input); None inputs stay None.
        result = np.array(
            [
                _collection_extract_single(
                    geometry=geom, primitivetype_id=pri_id, on_invalid=on_invalid
                )
                for geom, pri_id in zip(geometry, primitivetype_ids, strict=True)
            ]
        )

    # If input is GeoSeries, recover index
    if isinstance(geometry, GeoSeries):
        result = GeoSeries(result, index=geometry.index, crs=geometry.crs)

    return result


def _kept_types_mask(
    types: NDArray[np.integer], primitivetype_id: int
) -> NDArray[np.bool_]:
    """Return a boolean mask of the `types` values kept by the primitivetype.

    Fast alternative to np.isin, which has a large fixed overhead, especially
    for small arrays. For small arrays a Python-level loop with set membership
    is fastest, as it avoids the fixed dispatch overhead of several numpy
    operations; for larger arrays the vectorized loop below wins.
    """
    type_ids = PrimitiveType(primitivetype_id).shapely_type_ids
    if types.size <= 32:
        id_set = set(type_ids)
        return np.array([t in id_set for t in types.tolist()], dtype=bool)
    mask = np.zeros_like(types, dtype=bool)
    for type_id in type_ids:
        mask |= types == type_id
    return mask


def _collection_extract_single(
    geometry: BaseGeometry | None,
    primitivetype_id: int,
    on_invalid: OnInvalidType = "geometrycollection",
) -> BaseGeometry | None:
    if geometry is None:
        return None
    if primitivetype_id == 0:
        return geometry
    if isinstance(geometry, np.ndarray) and np.ndim(geometry) == 0:
        # geometry is a single-element ndarray: this is not supported
        raise ValueError(
            "input geometry is a 1-element ndarray, extract it using geometry.item()"
        )

    if isinstance(geometry, shapely.MultiPoint | shapely.Point):
        if primitivetype_id == 1:
            return geometry
    elif isinstance(geometry, shapely.LineString | shapely.MultiLineString):
        if primitivetype_id == 2:
            return geometry
    elif isinstance(geometry, shapely.MultiPolygon | shapely.Polygon):
        if primitivetype_id == 3:
            return geometry
    elif isinstance(geometry, shapely.GeometryCollection):
        # Extract the parts of the requested type: direct parts first, then the
        # results extracted from nested geometrycollections. The type dispatch is
        # hoisted out of the per-part recursion: only nested GeometryCollections
        # are recursed into, direct parts are filtered with isinstance checks
        # against the kept types.
        direct = []
        nested = []
        keep_types = PrimitiveType(primitivetype_id).shapely_types
        for geom in geometry.geoms:
            if isinstance(geom, keep_types):
                # Empty parts are dropped before merging, like in collect: shapely
                # cannot create multi-geometries with empty members.
                if not geom.is_empty:
                    direct.append(geom)
            elif isinstance(geom, shapely.GeometryCollection):
                extracted = _collection_extract_single(
                    geom, primitivetype_id=primitivetype_id, on_invalid=on_invalid
                )
                # Drop empty results as well, so an empty nested collection does
                # not change the result. None is impossible here (parts of a
                # geometrycollection are never None), but checked for safety.
                if extracted is not None and not extracted.is_empty:
                    nested.append(extracted)
            elif not isinstance(geom, BaseGeometry):
                # Known geometry types of a non-kept primitivetype are skipped,
                # like the recursive dispatch does; only non-geometry objects raise.
                # Unreachable: GeometryCollection can only contain BaseGeometry objects
                raise ValueError(  # pragma: no cover
                    f"Invalid/unsupported geometry(type): {geom}"
                )
        results = direct + nested

        if len(results) == 0:
            # No matching parts: collection input gives an empty multitype of the
            # asked type.
            return PrimitiveType(primitivetype_id).to_multitype.empty
        elif len(results) == 1:
            return results[0]

        # Flatten multipart results so they can be merged into a single multigeometry.
        # Note: deep nested GeometryCollections are flattened by the recursion above.
        if any(isinstance(g, BaseMultipartGeometry) for g in results):
            flattened = []
            for g in results:
                if isinstance(g, BaseMultipartGeometry):
                    flattened.extend(g.geoms)
                else:
                    flattened.append(g)
            results = flattened

        # Merge into a single multigeometry.
        results = np.array(results, dtype=object)
        if primitivetype_id == 1:
            result = shapely.multipoints(results)
        elif primitivetype_id == 2:
            result = shapely.multilinestrings(results)
        else:  # primitivetype_id == 3
            result = shapely.multipolygons(results)
            # A multipolygon with touching rings is not valid, so the on_invalid
            # policy determines what is returned in that case.
            assert isinstance(result, shapely.MultiPolygon)
            result = _validate_multipolygon(result, results.tolist(), on_invalid)

        assert isinstance(result, BaseGeometry)
        return result
    else:
        # Unreachable: all shapely geometry types are handled by the isinstance
        # checks above (Point, MultiPoint, LineString, MultiLineString, Polygon,
        # MultiPolygon, GeometryCollection)
        raise ValueError(  # pragma: no cover
            f"Invalid/unsupported geometry(type): {geometry}"
        )

    # No parts of the asked primitivetype were found: return an empty geometry of the
    # asked type. For atomic input an empty atomic geometry, for multi-type or
    # collection input an empty multitype.
    if isinstance(geometry, BaseMultipartGeometry):
        return PrimitiveType(primitivetype_id).to_multitype.empty

    return PrimitiveType(primitivetype_id).to_singletype.empty


def empty(geometrytype: int | GeometryType | None) -> BaseGeometry | None:
    """Generate an empty geometry of the type specified.

    Args:
        geometrytype: Geometrytype or geometrytype id of the empty geometry to return.

    Returns:
        Empty geometry of the type asked. For None input, the result is None.
    """
    if geometrytype is None:
        return None
    if not isinstance(geometrytype, GeometryType):
        geometrytype = GeometryType(geometrytype)

    return geometrytype.empty


def explode(geometry: BaseGeometry | None) -> NDArray[np.object_] | None:
    """Return the parts of the input as an array.

    Args:
        geometry: Geometry to explode.

    Returns:
        Array with the parts of the input geometry. For None input, the result is None.

    """
    warnings.warn(
        "Deprecated: use shapely.get_parts() instead", DeprecationWarning, stacklevel=2
    )
    if geometry is None:
        return None

    return shapely.get_parts(geometry)


"""
def force_geometrytype(
        geometry: BaseGeometry,
        dest_geometrytype: GeometryType) -> BaseGeometry:
    # Cast to destination geometrytype
    if dest_geometrytype is GeometryType.MULTIPOLYGON:
        gdf.geometry = [shapely.MultiPolygon([feature])
                        if type(feature) == shapely.Polygon
                        else feature for feature in gdf.geometry]
    elif dest_geometrytype is GeometryType.MULTIPOINT:
        gdf.geometry = [shapely.MultiPoint([feature])
                        if type(feature) == shapely.Point
                        else feature for feature in gdf.geometry]
    elif dest_geometrytype is GeometryType.MULTILINESTRING:
        gdf.geometry = [shapely.MultiLineString([feature])
                        if type(feature) == shapely.LineString
                        else feature for feature in gdf.geometry]
    elif dest_geometrytype in [
            GeometryType.POLYGON, GeometryType.POINT, GeometryType.LINESTRING]:
        logger.debug(f"geometrytype is {dest_geometrytype}, so no conversion is done")
    else:
        raise ValueError(f"Unsupported geometrytype: {dest_geometrytype}")
"""


def format_short(geometry: BaseGeometry | None) -> str:
    """Formats a geometry with only the first point included for display.

    Args:
        geometry: The geometry to format.

    Returns:
        A string representation of the geometry including only the first point.
    """
    if geometry is None:
        return "None"

    if isinstance(geometry, shapely.Point):
        return f"POINT({geometry.x} {geometry.y})"
    elif isinstance(geometry, (shapely.LinearRing | shapely.LineString)):
        first_point = shapely.get_point(geometry, 0)
        return (
            f"{type(geometry).__name__.upper()}({first_point.x} {first_point.y}, ...)"
        )
    elif isinstance(geometry, shapely.Polygon):
        first_point = shapely.get_point(geometry.exterior, 0)
        return f"POLYGON({first_point.x} {first_point.y}, ...)"
    elif isinstance(geometry, shapely.MultiPolygon):
        first_point = shapely.get_point(shapely.get_geometry(geometry, 0).exterior, 0)
        return f"MULTIPOLYGON(({first_point.x} {first_point.y}, ...)"
    elif isinstance(geometry, shapely.MultiPoint):
        if shapely.get_num_geometries(geometry) > 1:
            first_point = shapely.get_geometry(geometry, 0)
            return f"MULTIPOINT({first_point.x} {first_point.y}, ...)"
        else:
            first_point = shapely.get_geometry(geometry, 0)
            return f"MULTIPOINT({first_point.x} {first_point.y})"
    elif isinstance(geometry, shapely.MultiLineString):
        first_point = shapely.get_point(shapely.get_geometry(geometry, 0), 0)
        return f"MULTILINESTRING(({first_point.x} {first_point.y}, ...)"

    # Loop till it isn't a multipart geometry anymore
    result = ""
    multi = False
    while isinstance(geometry, shapely.GeometryCollection):
        if shapely.get_num_geometries(geometry) > 1:
            multi = True
        result += f"{type(geometry).__name__.upper()}("
        geometry = shapely.get_geometry(geometry, 0)

    suffix = ", ...)" if multi else ")"
    result += format_short(geometry)
    if not result.endswith(", ...)"):
        result += suffix

    return result


def get_parts_recursive(geometry: BaseGeometry | None):
    """Recursively get all parts of the input till only single geometries remain.

    Even if there is deep nesting of multipart geometries, all parts are extracted to
    one flat array.

    .. versionadded:: 0.6.0

    Args:
        geometry: Geometry to get the parts for.

    Returns:
        Array of simple geometries. For None input, the result is None.

    """
    if geometry is None:
        return None
    if not isinstance(geometry, BaseMultipartGeometry):
        return np.array([geometry])

    parts = shapely.get_parts(geometry)
    while True:
        new_parts = []
        multi_found = False
        for part in parts:
            if isinstance(part, BaseMultipartGeometry):
                # Multipart geometry -> get its parts as well
                subparts = shapely.get_parts(part)
                new_parts.append(subparts)
                multi_found = True
            else:
                new_parts.append([part])

        if multi_found:
            # At least one multipart geometry found -> continue
            parts = np.concatenate(new_parts)
        else:
            # No more multipart geometries found -> stop
            break

    return parts


def get_primitivetype_id(geometry) -> int | NDArray[np.number]:
    """Determines for each input geometry which is the primitive type of the geometry.

    Args:
        geometry: Geometry or arraylike.

    Returns:
        Int or array of integers with for each input geometry its Primitivetype_id. For
        None input, 0 (PrimitiveType.GEOMETRY) is returned, like for geometry
        collections.
    """
    # Prepare input
    geometry = _extract_0dim_ndarray(geometry)

    # If input is arraylike
    if _is_arraylike(geometry):
        # Determine which are geometry collections
        types = shapely.get_type_id(geometry)
        collections_mask = types == 7
        # Determine the "standard" dimensions an add 1 to get primitive type id
        primitivetype_id = shapely.get_dimensions(geometry) + 1

        # Overwrite primitivetype with 0 for geometrycollections
        primitivetype_id[collections_mask] = 0
    elif isinstance(geometry, shapely.GeometryCollection):
        primitivetype_id = 0
    else:
        primitivetype_id = shapely.get_dimensions(geometry) + 1

    return primitivetype_id


def _is_arraylike(a: Any) -> bool:
    return not isinstance(a, str) and hasattr(a, "__len__")


def make_valid(geometry, keep_collapsed: bool = True, only_if_invalid: bool = False):
    """Make the input geometry valid.

    If the input geometry is already valid, it will be returned. If the geometry must be
    split into multiple parts of the same type to be made valid, a multi-part geometry
    will be returned. If the geometry must be split into multiple parts of different
    types to be made valid, a GeometryCollection will be returned if
    `keep_collapsed=True`.

    Args:
        geometry: Geometry or arraylike.
        keep_collapsed: When False, geometry components that collapse to a lower
            dimensionality, for example a one-point linestring, are dropped. Defaults
            to True.
        only_if_invalid: When True, `is_valid` is ran before applying `make_valid` only
            for the geometries that need it. If many input geometries are valid this is
            faster.

    Returns:
        The valid version for each of the input geometries.
    """
    # Prepare input
    geometry = _extract_0dim_ndarray(geometry)
    if geometry is None:
        return None

    if only_if_invalid:
        is_valid = shapely.is_valid(geometry)

        # Apply make_valid only on the invalid geometries
        if np.count_nonzero(~is_valid) > 0:
            result = np.array(geometry)
            result[~is_valid] = _make_valid(result[~is_valid], keep_collapsed)
            result = _extract_0dim_ndarray(result)
        # No make_valid needed, but copy because we're supposed to return a copy
        elif not hasattr(geometry, "__len__"):
            result = copy.deepcopy(geometry)
        else:
            result = np.array(geometry)

    else:
        result = _make_valid(geometry, keep_collapsed)

    # If input is GeoSeries, return one with same index
    if isinstance(geometry, GeoSeries):
        return GeoSeries(result, index=geometry.index, crs=geometry.crs)

    return result


def _make_valid(geometry, keep_collapsed: bool = True):
    # Prepare input
    geometry = _extract_0dim_ndarray(geometry)

    result = shapely.make_valid(geometry)
    if not keep_collapsed:
        primitivetype = pygeoops.get_primitivetype_id(geometry)
        result = pygeoops.collection_extract(result, primitivetype=primitivetype)

    return result


def remove_inner_rings(
    geometry: shapely.Polygon | shapely.MultiPolygon | ZeroDimGeometryArray | None,
    min_area_to_keep: float,
    crs: str | pyproj.CRS | None,
) -> shapely.Polygon | shapely.MultiPolygon | None:
    """Remove (small) inner rings from a (multi)polygon.

    Args:
        geometry: Polygon geometry.
        min_area_to_keep: Keep the inner rings with at least this area in the
            coordinate units (typically m). If 0.0, no inner rings are kept.
        crs: The projection of the geometry. Passing None is fine if min_area_to_keep
            and/or the geometry is in a projected crs (not in degrees). Otherwise the/a
            crs should be passed.

    Raises:
        Exception: If the input geometry is no (multi)polygon.

    Returns:
        The resulting (multi)polygon. For None input, the result is None.
    """
    # If input geom is None, just return.
    if geometry is None:
        return None
    if crs is not None and isinstance(crs, str):
        crs = pyproj.CRS(crs)
    geometry = _extract_0dim_ndarray(geometry)

    # Define function to treat simple polygons
    def remove_inner_rings_polygon(
        geom_poly: shapely.Polygon,
        min_area_to_keep: float | None = None,
        crs: pyproj.CRS | None = None,
    ) -> shapely.Polygon:
        # If all inner rings need to be removed...
        if min_area_to_keep is None or min_area_to_keep == 0.0:
            # If there are no interior rings anyway, just return input
            if len(geom_poly.interiors) == 0:
                return geom_poly
            else:
                # Else create new polygon with only the exterior ring
                return shapely.Polygon(geom_poly.exterior)

        # If only small rings need to be removed... loop over them
        ring_coords_to_keep = []
        small_ring_found = False
        for ring in geom_poly.interiors:
            # Calculate area
            if crs is None:
                ring_area = shapely.Polygon(ring).area
            elif crs.is_projected is True:
                ring_area = shapely.Polygon(ring).area
            else:
                geod = crs.get_geod()
                assert geod is not None
                ring_area, _ = geod.geometry_area_perimeter(ring)

            # If ring area small, skip it, otherwise keep it
            if abs(ring_area) <= min_area_to_keep:
                small_ring_found = True
            else:
                ring_coords_to_keep.append(ring.coords)

        # If no small rings were found, just return input
        if small_ring_found is False:
            return geom_poly
        else:
            assert geom_poly.exterior is not None
            return shapely.Polygon(geom_poly.exterior.coords, ring_coords_to_keep)

    # If the input is a simple Polygon, apply remove on it and return.
    if isinstance(geometry, shapely.Polygon):
        return remove_inner_rings_polygon(geometry, min_area_to_keep, crs=crs)
    elif isinstance(geometry, shapely.MultiPolygon):
        # If the input is a MultiPolygon, apply remove on each Polygon in it.
        polys = []
        for poly in geometry.geoms:
            polys.append(remove_inner_rings_polygon(poly, min_area_to_keep, crs=crs))
        return shapely.MultiPolygon(polys)
    else:
        raise ValueError(
            f"remove_inner_rings impossible on {geometry.geom_type}: {geometry}"
        )


def subdivide(
    geometry: BaseGeometry | ZeroDimGeometryArray | None, num_coords_max: int = 1000
) -> NDArray[np.object_] | None:
    """Divide the input geometry to smaller parts using rectilinear lines.

    Args:
        geometry: The geometry to subdivide.
        num_coords_max: Number of coordinates per subdivision to aim for. In the
            current implementation, num_coords_max will be the average number of
            coordinates the subdividions will consist of. If <=0, no subdivision is
            applied. Defaults to 1000.

    Raises:
        ValueError: If geometry is not a shapely geometry.

    Returns:
        If geometry has < num_coords_max coordinates, the array will contain the input
        geometry. Otherwise it will contain subdivisions. For None input, the result is
        None.
    """
    if geometry is None:
        return None
    geometry = _extract_0dim_ndarray(geometry)
    if not isinstance(geometry, BaseGeometry):
        raise ValueError(f"geometry should be a shapely geometry, not {geometry}")

    if num_coords_max <= 0:
        return np.array([geometry])

    shapely.prepare(geometry)
    num_coords = shapely.get_num_coordinates(geometry)
    if num_coords <= num_coords_max:
        return np.array([geometry])
    else:
        grid = pygeoops.create_grid2(
            total_bounds=geometry.bounds,
            nb_squarish_tiles=math.ceil(num_coords / num_coords_max),
        )
        geom_divided = shapely.intersection(geometry, grid)
        input_primitivetype_id = pygeoops.get_primitivetype_id(geometry)
        assert isinstance(input_primitivetype_id, int | np.integer)
        geom_divided = pygeoops.collection_extract(
            geom_divided, primitivetype=int(input_primitivetype_id)
        )
        assert isinstance(geom_divided, np.ndarray)

        return geom_divided[~shapely.is_empty(geom_divided)]
