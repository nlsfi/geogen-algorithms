#  Copyright (c) 2026 National Land Survey of Finland (Maanmittauslaitos)
#
#  This file is part of geogen-algorithms.
#
#  SPDX-License-Identifier: MIT
from typing import ClassVar, override

import numpy as np
from geopandas import GeoDataFrame
from pydantic import Field
from shapely import force_2d

from geogenalg.application import (
    BaseAlgorithm,
    ReferenceDataInformation,
    supports_identity,
)
from geogenalg.continuity import flag_connections_to_reference
from geogenalg.core.geometry import (
    extend_lines_to_nearest,
    union_by_predicate,
)
from geogenalg.core.parallel import in_parallel
from geogenalg.split import explode_and_hash_id
from geogenalg.utility.validation import NON_COLLECTION_GEOMETRY_TYPES


@supports_identity
class ReconcileLinesToReference(BaseAlgorithm):
    """Reconcile lines to reference data.

    If lines intersect polygons in the target scale reference data, they will
    be clipped by the polygon. If lines cross other lines in the reference
    data, they will be renoded.

    If line ends are within the maximum_extension_length they may be extended
    to the closest feature in the target scale reference data. If reference
    data both of previous and target scale are given, only line ends which were
    previously connected but no longer are will be extended. If only target
    scale reference data is given, all unconnected line ends will be extended
    from (if within the length tolerance).

    If a line does not intersect anything in the reference data and does not
    meet the extension parameters it will be kept unchanged. Only lines which
    are fully within a reference polygon will be removed.
    """

    maximum_extension_length: float = Field(10.0, gt=0)
    """Maximum length of an extension."""
    maximum_extension_angle: float = Field(179.0, gt=0, le=180)
    """If an extension would create a turn larger than this angle in degrees
    the line end will not be extended."""
    disallow_non_simple: bool = False
    """If True, extensions which create a non-simple line are skipped."""
    reference_key_previous_scale: str = "previous_scale"
    """Reference key for the previous scale dataset. This optional reference
    data is used to find line ends which were connected to a reference
    feature before generalization. If not given, all line ends are considered
    to have been connected."""
    reference_key_target: str = "target"
    """Reference key for the target scale dataset. This mandatory reference
    data is used to find line ends which are no longer connected to a
    reference feature, and as the features to clip or extend those ends to."""

    valid_input_geometry_types: ClassVar = {"LineString"}
    reference_data_schema: ClassVar = {
        "reference_key_previous_scale": ReferenceDataInformation(
            required=False,
            valid_geometry_types=NON_COLLECTION_GEOMETRY_TYPES,
        ),
        "reference_key_target": ReferenceDataInformation(
            required=True,
            valid_geometry_types=NON_COLLECTION_GEOMETRY_TYPES,
        ),
    }

    @override
    def _execute(
        self,
        data: GeoDataFrame,
        reference_data: dict[str, GeoDataFrame],
    ) -> GeoDataFrame:
        previous_scale = reference_data.get(self.reference_key_previous_scale)
        target_scale = reference_data[self.reference_key_target]

        target_geoms = target_scale.geometry.to_numpy()

        gdf = data.copy()
        gdf.geometry = (
            in_parallel(gdf.geometry)
            .difference(
                union_by_predicate(
                    gdf.geometry,
                    # force_2d stops the targets' Z from being averaged into new nodes
                    force_2d(target_geoms),
                    "intersects",
                ),
            )
            .resolve_geoseries()
        )
        gdf = explode_and_hash_id(
            gdf.loc[~gdf.geometry.is_empty],
            "reconcilelinestoreference",
        )

        lines = gdf.geometry.to_numpy()
        connected_columns = ["_start_connected", "_end_connected"]
        was_connected = (
            np.ones((len(lines), 2), dtype=bool)
            if previous_scale is None
            else flag_connections_to_reference(gdf, previous_scale)[
                connected_columns
            ].to_numpy()
        )
        is_connected = flag_connections_to_reference(gdf, target_scale)[
            connected_columns
        ].to_numpy()

        to_extend = was_connected & ~is_connected

        gdf.geometry = extend_lines_to_nearest(
            lines,
            target_geoms,
            extend_start=to_extend[:, 0],
            extend_end=to_extend[:, 1],
            length_tolerance=self.maximum_extension_length,
            maximum_turn_angle=self.maximum_extension_angle,
            disallow_non_simple=self.disallow_non_simple,
        )

        return gdf
