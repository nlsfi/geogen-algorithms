#  Copyright (c) 2025 National Land Survey of Finland (Maanmittauslaitos)
#
#  This file is part of geogen-algorithms.
#
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from typing import ClassVar, Literal, cast, override

from geopandas.geodataframe import GeoDataFrame
from pydantic import Field
from shapely import coverage_clean

from geogenalg.analyze import calculate_coverage
from geogenalg.application import (
    BaseAlgorithm,
    ReferenceDataInformation,
    supports_identity,
)
from geogenalg.application.generalize_landcover import GeneralizeLandcover
from geogenalg.core.geometry import assign_nearest_z
from geogenalg.identity import hash_index_from_geometry
from geogenalg.merge import buffer_and_merge_polygons
from geogenalg.transform import boffet_areas
from geogenalg.utility.dataframe_processing import combine_gdfs


@supports_identity
class GeneralizeBuildingAreas(BaseAlgorithm):
    """Generalize polygons representing buildings.

    Input building data can be filtered out as follows

    Optionally parcel data can be passed as reference. Areas which are covered
    by enough parcels are turned to building areas.

    Output contains generalized building-area polygons.

    The algorithm does the following steps:
    - Creates building areas from building geometries (boffet areas).
    - If passed, creates building areas from parcels with enough building coverage.
    - Combines the results
    - Removes sections inside buffered road reference data (if provided)
    - Post-processes building areas using the GeneralizeLandcover algorithm
    - Optionally cleans the result into a coverage

    """

    parcel_coverage_threshold: float = Field(7.5, ge=0)
    """To determine parcels with "high" building density."""
    parcel_buffer_distance: float = Field(20, gt=0)
    """Buffer distance used to merge parcels."""
    building_size_filter_threshold: float = Field(4000.0, gt=0)
    """Buildings which a) belong to a filtered class and b) are larger than
    this threshold are filtered out."""
    building_filter_column: str = "building_function_id"
    """Name of the column which contains attributes used for filtering."""
    classes_for_filtering: frozenset[int | str] = frozenset()
    """Buildings which a) have one of these values and b) are larger than the
    size threshold are filtered out."""

    height_class_column: str = ""
    """Name of the column that contains building height classes."""

    tall_building_classes: frozenset[int | str] = frozenset()
    """Buildings belonging to these classes are treated as tall buildings."""

    height_area_class_column: str = "building_area_type"
    """Output column indicating normal or tall building areas."""

    buildings_simplify_tolerance: float = Field(10.0, ge=0)
    """Tolerance for building simplification (Douglas-Peucker)."""
    boffet_area_buffer: float = Field(10.0, gt=0)
    """The buffer size used to merge buildings that are close from each
    other."""
    boffet_area_erosion: float = Field(10.0, gt=0)
    """The erosion size to avoid the building area to expand too far from the
    buildings located on the edge."""
    near_area_distance: float = Field(50.0, gt=0)
    """Distance for building areas to be considered as near each other, affecting
    threshold used to filter small areas."""
    threshold_building_area_far: float = Field(20000.0, gt=0)
    """Minimum size for newly generated building areas far from other areas."""
    threshold_building_area_near: float = Field(4000.0, gt=0)
    """Minimum size for newly generated building areas near other areas."""
    roads_buffer_distance: float = Field(10.0, gt=0)
    """How large a section will be removed close to roads from building areas."""

    sliver_erosion_distance: float = Field(0.0, ge=0)
    """Buffer distance used to erode small slivers after separating building
    area types."""

    # parameters for GeneralizeLandCover
    positive_buffer: float = Field(10.0, ge=0)
    """Buffer to close narrow gaps."""
    negative_buffer: float = Field(-10.0, lt=0)
    """Negative buffer to remove narrow parts."""
    simplification_tolerance: float = Field(4.0, ge=0)
    """Tolerance for simplifying building areas."""
    hole_threshold: float = Field(7500, gt=0)
    """Area threshold for removing holes from building areas."""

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

    reference_key_parcels: str = "parcels"
    """Reference data key for parcel data. This optional reference data is
    intended to be a land parcel or similar polygonal dataset inside which
    buildings in the input data reside in. The parcel polygons are turned into
    building areas if they meet the coverage threshold. If not provided,
    building areas will be formed only by buffering the buildings."""
    reference_key_roads: str = "roads"
    """Reference data key for road data. This optional reference data is used
    to create a buffer area around the roads which is removed out of the
    generated building areas. The road data is intended to already be
    generalized to the target scale, although this is not strictly
    necessary."""
    reference_key_land_use: str = "landuse"
    """Reference data key for land-use area data. This optional reference data
    contains polygon features that may be merged into generated building areas
    when producing built-up areas. If not provided, only building areas are
    generated."""
    reference_key_land_use_large: str = "landuse_large"
    """Reference data key for land-use area data that is merged only when
    individual polygons exceed the configured area threshold."""
    land_use_area_threshold: float = Field(10000.0, ge=0)
    """Minimum area for optional land-use polygons."""

    valid_input_geometry_types: ClassVar = {"Polygon"}
    reference_data_schema: ClassVar = {
        "reference_key_parcels": ReferenceDataInformation(
            required=False,
            valid_geometry_types={
                "Polygon",
            },
        ),
        "reference_key_roads": ReferenceDataInformation(
            required=False,
            valid_geometry_types={
                "LineString",
            },
        ),
        "reference_key_land_use": ReferenceDataInformation(
            required=False,
            valid_geometry_types={
                "Polygon",
            },
        ),
        "reference_key_land_use_large": ReferenceDataInformation(
            required=False,
            valid_geometry_types={
                "Polygon",
            },
        ),
    }

    def _generalize_building_areas(
        self,
        buildings: GeoDataFrame,
        reference_data: dict[str, GeoDataFrame],
    ) -> GeoDataFrame:
        reference_roads = (
            reference_data[self.reference_key_roads]
            if self.reference_key_roads in reference_data
            else GeoDataFrame(geometry=[], crs=buildings.crs)
        )

        if self.classes_for_filtering:
            gdf = buildings.loc[
                ~(
                    (
                        buildings[self.building_filter_column].isin(
                            self.classes_for_filtering
                        )
                    )
                    & (buildings.geometry.area > self.building_size_filter_threshold)
                )
            ]
        else:
            gdf = buildings

        gdf.geometry = gdf.simplify(self.buildings_simplify_tolerance)

        gdf = boffet_areas(
            gdf,
            self.boffet_area_buffer,
            self.boffet_area_erosion,
        )

        if self.reference_key_parcels in reference_data:
            parcels_gdf = calculate_coverage(
                buildings, reference_data[self.reference_key_parcels], "coverage"
            )
            parcels_gdf = parcels_gdf.loc[
                parcels_gdf["coverage"] > self.parcel_coverage_threshold
            ]

            parcels_gdf = buffer_and_merge_polygons(
                parcels_gdf,
                self.parcel_buffer_distance,
            ).explode()

            if parcels_gdf.geometry.name != gdf.geometry.name:
                parcels_gdf = parcels_gdf.rename_geometry(gdf.geometry.name)

            gdf = combine_gdfs(
                [
                    parcels_gdf,
                    gdf,
                ]
            )

        gdf = gdf.dissolve().explode().reset_index(drop=True)

        gdf = GeneralizeLandcover(
            positive_buffer=self.positive_buffer,
            negative_buffer=self.negative_buffer,
            simplification_tolerance=self.simplification_tolerance,
            hole_threshold=self.hole_threshold,
            smoothing=False,
            # skip filtering here, because we need to consider if area is close
            # or far from other areas
            area_threshold=0.0,
            # coverage cleaning is done at the end of the algorithm instead
            coverage_cleaning=False,
            coverage_gap_width=0.0,
            coverage_snapping_distance=-1.0,
            coverage_merge_strategy="max_area",
        ).execute(gdf)

        if gdf.empty:
            # GeneralizeLandCover may have eroded all areas away, which
            # will cause overlay() to fail later -> return early
            return GeoDataFrame(
                {self.height_area_class_column: []},
                geometry=[],
                crs=gdf.crs,
            )

        # Remove sections from building areas which are too close to the
        # reference roads
        buffered_network = reference_roads.geometry.buffer(
            self.roads_buffer_distance
        ).to_frame()

        gdf = gdf.overlay(cast("GeoDataFrame", buffered_network), how="difference")
        return gdf.dissolve().explode().reset_index(drop=True)

    @override
    def _execute(
        self,
        data: GeoDataFrame,
        reference_data: dict[str, GeoDataFrame],
    ) -> GeoDataFrame:
        copy = data.copy()

        tall_gdf = GeoDataFrame(geometry=[], crs=data.crs)

        if self.height_class_column and self.tall_building_classes:
            tall_gdf = copy.loc[
                copy[self.height_class_column].isin(self.tall_building_classes),
                [copy.geometry.name, self.building_filter_column],
            ].copy()

        gdf = self._generalize_building_areas(
            copy,
            reference_data,
        )

        if not tall_gdf.empty:
            tall_gdf = self._generalize_building_areas(
                tall_gdf,
                reference_data,
            )

        if not tall_gdf.empty:
            gdf = gdf.overlay(
                tall_gdf,
                how="difference",
            )

        if self.reference_key_land_use in reference_data:
            land_use = reference_data[self.reference_key_land_use]

            if land_use.geometry.name != gdf.geometry.name:
                land_use = land_use.rename_geometry(gdf.geometry.name)

            gdf = combine_gdfs(
                [
                    gdf,
                    land_use,
                ]
            )

        if self.reference_key_land_use_large in reference_data:
            land_use_large = reference_data[self.reference_key_land_use_large]

            if land_use_large.geometry.name != gdf.geometry.name:
                land_use_large = land_use_large.rename_geometry(gdf.geometry.name)

            land_use_large = land_use_large.loc[
                land_use_large.geometry.area <= self.land_use_area_threshold
            ]

            gdf = combine_gdfs(
                [
                    gdf,
                    land_use_large,
                ]
            )

        gdf = gdf.dissolve().explode(as_index=False).reset_index(drop=True)

        gdf = GeneralizeLandcover(
            positive_buffer=0,
            negative_buffer=0,
            simplification_tolerance=0,
            hole_threshold=self.land_use_area_threshold,
            smoothing=False,
            area_threshold=0.0,
        ).execute(gdf)

        gdf[self.height_area_class_column] = 1

        if not tall_gdf.empty:
            tall_gdf[self.height_area_class_column] = 2

        result = combine_gdfs(
            [
                gdf,
                tall_gdf,
            ]
        )

        result = result.explode().reset_index(drop=True)

        # Calculate distance to nearest building area
        distances = (
            result.sjoin_nearest(
                result.loc[result.geometry.area > self.threshold_building_area_far],
                distance_col="distance_to_nearest",
                exclusive=True,
            )["distance_to_nearest"]
            .groupby(level=0)
            .min()
        )

        # result = result.assign(distance_to_nearest=distances)

        result["distance_to_nearest"] = distances.values

        result = result.drop_duplicates()

        is_near = result["distance_to_nearest"] <= self.near_area_distance
        is_far = ~is_near

        area = result.geometry.area

        result = result.loc[
            (is_near & (area > self.threshold_building_area_near))
            | (is_far & (area > self.threshold_building_area_far))
        ]

        result = result.drop("distance_to_nearest", axis=1)

        result.geometry = result.geometry.buffer(
            -self.sliver_erosion_distance,
            join_style="bevel",
        ).buffer(
            self.sliver_erosion_distance,
            join_style="bevel",
        )

        if self.coverage_cleaning:
            result.geometry = coverage_clean(
                result.geometry,
                gap_width=self.coverage_gap_width,
                snapping_distance=self.coverage_snapping_distance,
                merge_strategy=self.coverage_merge_strategy,
            )
            result = result.loc[~result.geometry.is_empty]
            result = result.explode().reset_index(drop=True)

        result = assign_nearest_z(data, result)
        return hash_index_from_geometry(result, "buildingareas")
