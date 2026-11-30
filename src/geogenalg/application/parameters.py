#  Copyright (c) 2025 National Land Survey of Finland (Maanmittauslaitos)
#
#  This file is part of geogen-algorithms.
#
#  SPDX-License-Identifier: MIT
from typing import Literal

from geopandas import GeoDataFrame
from pydantic import BaseModel, Field
from shapely import coverage_clean


class CoverageCleanerParameters(BaseModel):
    """Parameters and helper for optionally cleaning results into a coverage."""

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

    def _clean_coverage(self, gdf: GeoDataFrame) -> GeoDataFrame:
        gdf = gdf.copy()
        gdf.geometry = coverage_clean(
            gdf.geometry,
            gap_width=self.coverage_gap_width,
            snapping_distance=self.coverage_snapping_distance,
            merge_strategy=self.coverage_merge_strategy,
        )
        return gdf.loc[~gdf.geometry.is_empty]
