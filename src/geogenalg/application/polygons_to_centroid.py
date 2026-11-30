#  Copyright (c) 2025 National Land Survey of Finland (Maanmittauslaitos)
#
#  This file is part of geogen-algorithms.
#
#  SPDX-License-Identifier: MIT
from typing import ClassVar, override

from geopandas import GeoDataFrame
from shapely import centroid

from geogenalg.application import BaseAlgorithm, supports_identity
from geogenalg.core.geometry import assign_nearest_z


@supports_identity
class PolygonsToCentroid(BaseAlgorithm):
    """Transforms polygons to their centroids.

    Reference data is not used for this algorithm.
    """

    valid_input_geometry_types: ClassVar = {"Polygon"}

    @override
    def _execute(
        self,
        data: GeoDataFrame,
        reference_data: dict[str, GeoDataFrame],
    ) -> GeoDataFrame:
        gdf = data.copy()
        gdf.geometry = centroid(gdf.geometry.to_numpy())

        return assign_nearest_z(data, gdf)
