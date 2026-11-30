#  Copyright (c) 2025 National Land Survey of Finland (Maanmittauslaitos)
#
#  This file is part of geogen-algorithms.
#
#  SPDX-License-Identifier: MIT

from typing import ClassVar, Literal

from geopandas import GeoDataFrame
from pydantic import Field
from shapely import coverage_clean, remove_repeated_points
from shapelysmooth import chaikin_smooth

from geogenalg.application import BaseAlgorithm, supports_identity
from geogenalg.core.geometry import assign_nearest_z
from geogenalg.core.parallel import in_parallel
from geogenalg.identity import hash_duplicate_indexes, hash_index_from_old_ids
from geogenalg.merge import dissolve_and_inherit_attributes
from geogenalg.selection import remove_small_holes, remove_small_polygons
from geogenalg.split import explode_and_hash_id


@supports_identity
class GeneralizeLandcover(BaseAlgorithm):
    """Generalize polygon data representing a land cover class.

    Input should be a polygon dataset. This algorithm can process only one
    dataset at a time, as generalization parameters need to be adjusted
    between different classes and scales to achieve a good cartographic result.

    Reference data is not used in this algorithm.

    Output is a GeoDataFrame with generalized land cover polygons.

    The algorithm does the following steps:
    - Merges polygons with narrow gaps by buffering geometries
    - Removes narrow polygon parts by negatively buffering geometries
    - Simplifies polygons using `simplification_tolerance`
    - Optionally smooths polygons
    - Removes areas with area under given `area_threshold`
    - Removes holes with area under given `hole_threshold`
    - Optionally cleans into a coverage
    """

    positive_buffer: float = Field(10.0, ge=0)
    """Buffer to close narrow gaps."""
    negative_buffer: float = Field(-10.0, le=0)
    """Negative buffer to remove narrow parts."""
    simplification_tolerance: float = Field(5.0, ge=0)
    """Tolerance used for geometry simplification."""
    area_threshold: float = Field(2500.0, ge=0)
    """Minimum polygon area to retain."""
    hole_threshold: float = Field(2500.0, ge=0)
    """Minimum area of holes to retain."""
    smoothing: bool = False
    """If True, polygons will be smoothed."""
    buffer_join_style: Literal["round", "mitre", "bevel"] = "bevel"
    """Join style used in buffer operations."""
    group_by: frozenset[str] = frozenset()
    """Column(s) whose values define the groups to be dissolved."""
    coverage_cleaning: bool = False
    """If True, the result will be cleaned into a polygonal coverage, i.e. any
    overlap will be removed and small gaps removed (see
    `coverage_gap_width`)."""
    coverage_gap_width: float = Field(0.0, ge=0)
    """Enclosed gaps between polygons narrower than this are merged. Depends on
    `coverage_cleaning`."""
    coverage_snapping_distance: float = Field(-1.0, ge=-1)
    """Vertexes which are closer than this will be merged together. Depends on
    `coverage_cleaning`. -1 is a special value, if set the distance will be
    automatically calculated based on the extend of the data."""
    coverage_merge_strategy: Literal[
        "longest_border", "max_area", "min_area", "min_index"
    ] = "max_area"
    """Determines which polygon overlapping areas and gaps are merged into.
    Depends on `coverage_cleaning`."""

    valid_input_geometry_types: ClassVar = {"Polygon"}

    def _execute(
        self,
        data: GeoDataFrame,
        reference_data: dict[str, GeoDataFrame],  # noqa: ARG002
    ) -> GeoDataFrame:
        result_gdf = data.copy()

        group_by = None if not self.group_by else list(self.group_by)

        def _buffer(gdf: GeoDataFrame, distance: float) -> None:
            gdf.geometry = (
                in_parallel(gdf.geometry)
                .buffer(distance, join_style=self.buffer_join_style)
                .resolve_geoseries()
            )

        # Create a positive_buffer to close narrow gaps between polygons
        _buffer(result_gdf, self.positive_buffer)

        result_gdf = explode_and_hash_id(result_gdf, "landcover")
        result_gdf = dissolve_and_inherit_attributes(
            input_gdf=result_gdf,
            by_column=group_by,
        )
        result_gdf = hash_index_from_old_ids(result_gdf, "landcover", "old_ids")

        # Create a negative buffer to restore polygons back to their original size and
        # remove narrow polygon parts
        negative_buffer = -abs(self.negative_buffer)
        total_negative_buffer = negative_buffer - self.positive_buffer
        _buffer(result_gdf, total_negative_buffer)

        # Restore polygons to their original size with a positive buffer
        _buffer(result_gdf, -negative_buffer)

        result_gdf = explode_and_hash_id(result_gdf, "landcover")
        result_gdf = dissolve_and_inherit_attributes(
            input_gdf=result_gdf,
            by_column=group_by,
        )
        result_gdf = hash_index_from_old_ids(result_gdf, "landcover", "old_ids")
        result_gdf = result_gdf.loc[~result_gdf.geometry.is_empty]

        # Simplify the polygons
        result_gdf.geometry = result_gdf.geometry.simplify(
            self.simplification_tolerance, preserve_topology=True
        )

        # Smooth the polygons if smoothing is wanted
        if self.smoothing:
            result_gdf.geometry = result_gdf.geometry.apply(chaikin_smooth)
            result_gdf.geometry = remove_repeated_points(
                result_gdf.geometry,
                tolerance=1e-5,
            )

        # Remove polygons smaller than the area_threshold
        result_gdf = remove_small_polygons(result_gdf, self.area_threshold)

        # Remove holes smaller than the hole_threshold and return
        result_gdf = remove_small_holes(result_gdf, self.hole_threshold)

        if self.coverage_cleaning:
            result_gdf.geometry = coverage_clean(
                result_gdf.geometry,
                gap_width=self.coverage_gap_width,
                snapping_distance=self.coverage_snapping_distance,
                merge_strategy=self.coverage_merge_strategy,
            )
            result_gdf = result_gdf.loc[~result_gdf.geometry.is_empty]
            result_gdf = explode_and_hash_id(result_gdf, "landcover")
        else:
            result_gdf = hash_duplicate_indexes(result_gdf, "landcover")

        # Assign nearest z values from source gdf
        return assign_nearest_z(data, result_gdf)
