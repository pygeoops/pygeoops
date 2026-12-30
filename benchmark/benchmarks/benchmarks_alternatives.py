"""Module to benchmark alternative implementations for some operations."""

import logging
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from shapely.tests.common import all_types

from benchmark.benchmarker import RunResult, current_function_name
from benchmark.benchmarks import testdata

logger = logging.getLogger(__name__)


def _get_package() -> str:
    return "alternatives"


def _get_version() -> str:
    return "1.0"


def collection_extract_geopandas(tmp_dir: Path) -> RunResult:
    """Extract polygons using geopandas explode/dissolve."""
    # Init
    function_name = current_function_name()
    input_path = testdata.TestFile.AGRIPRC_2018.get_file(tmp_dir)
    geoms_gdf = gpd.read_file(input_path, engine="pyogrio")

    # Go!
    start_time = datetime.now()
    # This is a (private) implementation in geopandas
    geoms_gdf = _collection_extract_geopandas(geoms_gdf, geom_type="Polygon")
    operation_descr = f"{function_name} on agri parcel layer BEFL (~500k polygons)"
    result = RunResult(
        package=_get_package(),
        package_version=_get_version(),
        operation=function_name,
        secs_taken=(datetime.now() - start_time).total_seconds(),
        operation_descr=operation_descr,
        run_details=None,
    )

    # geoms_gdf.to_file(tmp_dir / f"{function_name}_output.gpkg", engine="pyogrio")

    # Cleanup and return
    return result


def _collection_extract_geopandas(df, geom_type):
    # Check input
    if geom_type in ["Polygon", "MultiPolygon"]:
        geom_types = ["Polygon", "MultiPolygon"]
    elif geom_type in ["LineString", "MultiLineString", "LinearRing"]:
        geom_types = ["LineString", "MultiLineString", "LinearRing"]
    elif geom_type in ["Point", "MultiPoint"]:
        geom_types = ["Point", "MultiPoint"]
    else:
        raise TypeError(f"`geom_type` does not support {geom_type}.")

    result = df.copy()

    # First we filter the geometry types inside GeometryCollections objects
    # (e.g. GeometryCollection([polygon, point]) -> polygon)
    # we do this separately on only the relevant rows, as this is an expensive
    # operation (an expensive no-op for geometry types other than collections)
    is_collection = result.geom_type == "GeometryCollection"
    if is_collection.any():
        geom_col = result._geometry_column_name
        collections = result[[geom_col]][is_collection]

        exploded = collections.reset_index(drop=True).explode(index_parts=True)
        exploded = exploded.reset_index(level=0)

        exploded.loc[~exploded.geom_type.isin(geom_types), geom_col] = None

        # level_0 created with above reset_index operation
        # and represents the original geometry collections
        # TODO avoiding dissolve to call union_all in this case could further
        # improve performance (we only need to collect geometries in their
        # respective Multi version)
        dissolved = exploded.dissolve(by="level_0")
        result.loc[is_collection, geom_col] = dissolved[geom_col].values

    # Now we filter all geometries (in theory we don't need to do this
    # again for the rows handled above for GeometryCollections, but filtering
    # them out is probably more expensive as simply including them when this
    # is typically about only a few rows)
    result = result.loc[result.geom_type.isin(geom_types)]

    return result


def collection_extract_shapely(tmp_dir: Path) -> RunResult:
    """Extract polygons using shapely vectorized functions."""
    # Init
    function_name = current_function_name()
    input_path = testdata.TestFile.AGRIPRC_2018.get_file(tmp_dir)
    geoms_gdf = gpd.read_file(input_path, engine="pyogrio")

    # Go!
    start_time = datetime.now()
    # This is a (private) implementation in geopandas
    geoms_gdf = _collection_extract_shapely(geoms_gdf, geom_type="Polygon")
    operation_descr = f"{function_name} on agri parcel layer BEFL (~500k polygons)"
    result = RunResult(
        package=_get_package(),
        package_version=_get_version(),
        operation=function_name,
        secs_taken=(datetime.now() - start_time).total_seconds(),
        operation_descr=operation_descr,
        run_details=None,
    )

    # geoms_gdf.to_file(tmp_dir / f"{function_name}_output.gpkg", engine="pyogrio")

    # Cleanup and return
    return result


def _collection_extract_shapely(df, geom_type):
    # Make a GeometryCollection, then convert that to an array
    geom_collection = shapely.geometrycollections(all_types)
    geoms = np.array(geom_collection.geoms)

    # Get a specific geometry type type
    geoms[shapely.get_type_id(geoms) == shapely.GeometryType.LINESTRING]
    # array([<LINESTRING (0 0, 1 0, 1 1)>], dtype=object)

    # Get geometries with an inherent dimensionality
    geoms[shapely.get_dimensions(geoms) == 0]
    # array([<POINT (2 3)>, <MULTIPOINT (0 0, 1 2)>], dtype=object)
