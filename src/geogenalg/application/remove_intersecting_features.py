#  Copyright (c) 2025 National Land Survey of Finland (Maanmittauslaitos)
#
#  This file is part of geogen-algorithms.
#
#  SPDX-License-Identifier: MIT
from typing import ClassVar, override

import numpy as np
from geopandas import GeoDataFrame
from shapely import STRtree

from geogenalg.application import (
    BaseAlgorithm,
    ReferenceDataInformation,
    supports_identity,
)


@supports_identity
class RemoveIntersectingFeatures(BaseAlgorithm):
    """Remove features which intersect with mask data.

    Remaining features are returned unchanged.
    """

    reference_key: str = "mask"
    """Reference data key for mask data. This mandatory reference data is used
    as a mask layer over the input data. Features in the input data which
    intersect the mask are removed."""

    valid_input_geometry_types: ClassVar = {
        "LineString",
        "Polygon",
        "MultiLineString",
        "MultiPolygon",
        "Point",
        "MultiPoint",
        "LinearRing",
    }

    reference_data_schema: ClassVar = {
        "reference_key": ReferenceDataInformation(
            required=True,
            valid_geometry_types={
                "LineString",
                "Polygon",
                "MultiLineString",
                "MultiPolygon",
                "Point",
                "MultiPoint",
                "LinearRing",
            },
        )
    }
    requires_projected_crs: ClassVar = False

    @override
    def _execute(
        self,
        data: GeoDataFrame,
        reference_data: dict[str, GeoDataFrame],
    ) -> GeoDataFrame:
        geoms = data.geometry.to_numpy()
        mask_geoms = reference_data[self.reference_key].geometry.to_numpy()

        intersecting, _ = STRtree(mask_geoms).query(geoms, predicate="intersects")

        keep = np.ones(len(data), dtype=bool)
        keep[intersecting] = False

        return data.loc[keep].copy()
