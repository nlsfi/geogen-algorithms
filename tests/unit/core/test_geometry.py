#  Copyright (c) 2025 National Land Survey of Finland (Maanmittauslaitos)
#
#  This file is part of geogen-algorithms.
#
#  SPDX-License-Identifier: MIT
import math
import re
from collections.abc import Callable
from typing import Literal
from warnings import catch_warnings

import numpy as np
import pytest
from geopandas import GeoDataFrame, GeoSeries
from geopandas.testing import assert_geoseries_equal
from pandas import DataFrame
from pandas.testing import assert_frame_equal
from scipy.spatial import Voronoi
from shapely import (
    GeometryCollection,
    MultiPolygon,
    box,
    coverage_clean,
    equals,
    equals_exact,
    equals_identical,
    from_wkt,
    get_coordinates,
    length,
    normalize,
    to_wkt,
    unary_union,
)
from shapely.geometry import (
    LinearRing,
    LineString,
    MultiLineString,
    MultiPoint,
    Point,
    Polygon,
)
from shapely.geometry.base import BaseGeometry, BaseMultipartGeometry

from geogenalg.core.exceptions import (
    GeometryOperationError,
    GeometryTypeError,
)
from geogenalg.core.geometry import (
    Dimensions,
    LineExtendFrom,
    _centerline_voronoi_ridges,
    _chains_to_lines,
    add_topological_point,
    add_topological_points,
    angle_difference,
    assign_nearest_z,
    assign_z_from_attribute,
    build_collinear_chains,
    centerline,
    centerline_length,
    chaikin_smooth_conditional,
    chaikin_smooth_keep_topology,
    circular_direction_difference,
    concatenate_lines,
    create_crossing_line_at_vertex,
    elongation,
    ensure_geoms,
    equalize_z,
    explode_line,
    extend_line_by,
    extend_line_to_nearest,
    extend_lines_to_nearest,
    extract_interior_rings,
    extract_interior_rings_gdf,
    extract_interior_rings_of_union,
    fill_gaps,
    gaussian_smooth,
    get_connected_segments,
    get_connected_unit_vectors,
    get_contiguous_line_components,
    get_end_points,
    get_line_connection_points,
    get_topological_points,
    insert_vertex,
    largest_part,
    line_length_weighted_directions,
    line_mean_direction,
    lines_to_segments,
    make_valid_ensure_polygon,
    make_valid_extract_linestrings,
    make_valid_extract_polygons,
    make_valid_merge_parts,
    mean_segment_lengths,
    mean_z,
    move_to_point,
    node_non_simple,
    orient_line_toward_point,
    oriented_envelope_dimensions,
    perforate_polygons_with_gdf_exteriors,
    point_on_line,
    polygon_rings_to_multilinestring,
    ramer_douglas_peucker_simplify_keep_coords,
    remove_holes,
    remove_line_segments_at_wide_sections,
    remove_small_parts,
    scale_line_to_length,
    segment_bearing,
    segment_direction,
    smooth_around_connection_point_of_two_lines,
    snap_to_closest_vertex_or_segment,
    snap_to_grid,
    split_line_at_distances,
    split_linear_geometry,
    substring,
    union_by_predicate,
    visvalingam_whyatt_simplify_conditional,
)
from geogenalg.core.graph import label_chains

CENTERLINE_TEST_RECTANGLE = Polygon([(0, 0), (20, 0), (20, 2), (0, 2)])


@pytest.mark.parametrize(
    ("input_geoseries", "extra_skip_coords", "expected_geoseries"),
    [
        (
            GeoSeries(),
            [],
            GeoSeries(),
        ),
        (
            GeoSeries(
                [
                    box(0, 0, 2, 2),
                    box(0, 2, 2, 4),
                    box(0, 4, 2, 5),
                ]
            ),
            None,
            GeoSeries(
                [
                    Polygon(
                        [
                            [2, 0.5],
                            [2, 2],
                            [0, 2],
                            [0, 0.5],
                            [0.5, 0],
                            [1.5, 0],
                            [2, 0.5],
                        ]
                    ),
                    box(0, 2, 2, 4),
                    Polygon(
                        [
                            [2, 4],
                            [2, 4.75],
                            [1.5, 5],
                            [0.5, 5],
                            [0, 4.75],
                            [0, 4],
                            [2, 4],
                        ]
                    ),
                ]
            ),
        ),
    ],
    ids=[
        "empty series",
        "middle box not smoothed",
    ],
)
def test_chaikin_smooth_keep_topology(
    input_geoseries: GeoSeries,
    extra_skip_coords: list[Point] | MultiPoint | None,
    expected_geoseries: GeoSeries,
):
    assert_geoseries_equal(
        chaikin_smooth_keep_topology(
            input_geoseries,
            1,
            extra_skip_coords=extra_skip_coords,
        ),
        expected_geoseries,
    )


@pytest.mark.parametrize(
    (
        "input_geometry",
        "skip_coords",
        "iterations",
        "distance_threshold",
        "expected_geometry",
    ),
    [
        (
            LineString(
                [
                    [0, 0],
                    [1, 1],
                    [1, 2],
                ]
            ),
            set(),
            1,
            None,
            LineString(
                [
                    [0, 0],
                    [0.25, 0.25],
                    [0.75, 0.75],
                    [1, 1.25],
                    [1, 1.75],
                    [1, 2],
                ]
            ),
        ),
        (
            LineString(
                [
                    [0, 0],
                    [1, 1],
                    [1, 2],
                ]
            ),
            {(1.0, 1.0)},
            1,
            None,
            LineString(
                [
                    [0, 0],
                    [0.25, 0.25],
                    [1, 1],
                    [1, 1.75],
                    [1, 2],
                ]
            ),
        ),
        (
            LineString(
                [
                    [0, 0],
                    [1, 1],
                    [1, 2],
                ]
            ),
            {(1.0, 1.0)},
            2,
            None,
            LineString(
                [
                    [0, 0],
                    [0.0625, 0.0625],
                    [0.1875, 0.1875],
                    [0.4375, 0.4375],
                    [1, 1],
                    [1, 1.5625],
                    [1, 1.8125],
                    [1, 1.9375],
                    [1, 2],
                ]
            ),
        ),
        (
            box(0, 0, 1, 1),
            set(),
            1,
            None,
            Polygon(
                [
                    [1, 0.25],
                    [1, 0.75],
                    [0.75, 1],
                    [0.25, 1],
                    [0, 0.75],
                    [0, 0.25],
                    [0.25, 0],
                    [0.75, 0],
                    [1, 0.25],
                ]
            ),
        ),
        (
            box(0, 0, 1, 1),
            {(0.0, 0.0)},
            1,
            None,
            Polygon(
                [
                    [1, 0.25],
                    [1, 0.75],
                    [0.75, 1],
                    [0.25, 1],
                    [0, 0.75],
                    [0, 0],
                    [0.75, 0],
                    [1, 0.25],
                ]
            ),
        ),
        (
            box(0, 0, 1, 1),
            {(0.0, 0.0), (1.0, 1.0)},
            1,
            None,
            Polygon(
                [
                    [1, 0.25],
                    [1, 1],
                    [0.25, 1],
                    [0, 0.75],
                    [0, 0],
                    [0.75, 0],
                    [1, 0.25],
                ]
            ),
        ),
        (
            LineString(
                [
                    [0, 0],
                    [0, 1],
                    [1, 1],
                    [1, 10],
                    [2, 10],
                ]
            ),
            set(),
            1,
            2.0,
            LineString(
                [
                    [0.0, 0.0],
                    [0.0, 0.25],
                    [0.0, 0.75],
                    [0.25, 1.0],
                    [1.0, 1.0],
                    [1.0, 10.0],
                    [1.75, 10.0],
                    [2.0, 10.0],
                ]
            ),
        ),
        (
            LineString(
                [
                    [0, 0],
                    [1, 1],
                    [2, 2],
                    [10, 2],
                ]
            ),
            {(1.0, 1.0)},
            1,
            1.5,
            LineString(
                [
                    [0.0, 0.0],
                    [0.25, 0.25],
                    [1.0, 1.0],
                    [2.0, 2.0],
                    [10.0, 2.0],
                ]
            ),
        ),
        (
            box(0, 0, 10, 1),
            set(),
            5,
            2.0,
            Polygon(
                [
                    [10.0, 0.0],
                    [10.0, 1.0],
                    [0.0, 1.0],
                    [0.0, 0.0],
                    [10.0, 0.0],
                ]
            ),
        ),
    ],
    ids=[
        "three_point_linestring_no_skip",
        "three_point_linestring_skip_one",
        "three_point_linestring_skip_one_two_iterations",
        "square_polygon_no_skip",
        "square_polygon_skip_one",
        "square_polygon_skip_two",
        "linestring_skip_long_segments_over_distance_threshold",
        "linestring_combine_skip_coords_and_distance_threshold",
        "polygon_rectangle_skip_long_edges_over_distance_threshold",
    ],
)
def test_chaikin_smooth_conditional(
    input_geometry: LineString | Polygon,
    skip_coords: set[tuple[float, float]],
    iterations: int,
    distance_threshold: float | None,
    expected_geometry: LineString | Polygon,
):
    assert (
        chaikin_smooth_conditional(
            input_geometry,
            skip_coords=skip_coords,
            iterations=iterations,
            distance_threshold=distance_threshold,
        )
        == expected_geometry
    )

    geoseries_result = chaikin_smooth_conditional(
        GeoSeries(input_geometry),
        skip_coords=skip_coords,
        iterations=iterations,
        distance_threshold=distance_threshold,
    )

    assert len(geoseries_result) == 1
    assert geoseries_result.iloc[0] == expected_geometry

    array_result = chaikin_smooth_conditional(
        np.array([input_geometry]),
        skip_coords=skip_coords,
        iterations=iterations,
        distance_threshold=distance_threshold,
    )

    assert len(array_result) == 1
    assert array_result[0] == expected_geometry


@pytest.mark.parametrize(
    ("input_geoseries", "expected_points"),
    [
        (
            GeoSeries(),
            np.array([], dtype="object"),
        ),
        (
            GeoSeries(Point(0, 0)),
            np.array([], dtype="object"),
        ),
        (
            GeoSeries(
                [
                    LineString([[0, 0], [0, 1]]),
                    LineString([[0, 0], [0, -1]]),
                ]
            ),
            np.array([Point(0, 0)]),
        ),
        (
            GeoSeries(
                [
                    LineString([[0, 0], [0, 1]]),
                    LineString([[0, 0], [0, -1]]),
                    LineString([[0, 0], [-1, 0]]),
                ]
            ),
            np.array([Point(0, 0)]),
        ),
        (
            GeoSeries(
                [
                    box(0, 0, 2, 2),
                    box(0, 2, 2, 4),
                    box(0, 4, 2, 5),
                ]
            ),
            np.array(
                [
                    Point(0, 2),
                    Point(0, 4),
                    Point(2, 2),
                    Point(2, 4),
                ]
            ),
        ),
    ],
    ids=[
        "empty series",
        "no points",
        "two geoms, one shared point",
        "three geoms, one shared point",
        "polygons, many shared points",
    ],
)
def test_get_topological_points(
    input_geoseries: GeoSeries,
    expected_points: np.ndarray,
):
    assert get_topological_points(input_geoseries).tolist() == expected_points.tolist()


@pytest.mark.parametrize(
    ("input_geoms", "gdf", "expected_geoms"),
    [
        pytest.param(
            GeoSeries([box(0, 0, 20, 20)]),
            GeoDataFrame(
                geometry=[
                    box(5, 5, 6, 6),
                    box(7, 7, 8, 8),
                ],
            ),
            GeoSeries(
                [
                    Polygon(
                        shell=[[0, 0], [0, 20], [20, 20], [20, 0], [0, 0]],
                        holes=[
                            [[6, 5], [6, 6], [5, 6], [5, 5], [6, 5]],
                            [[8, 7], [8, 8], [7, 8], [7, 7], [8, 7]],
                        ],
                    ),
                ],
            ),
            id="two exteriors",
        ),
        pytest.param(
            GeoSeries([box(0, 0, 20, 20)]),
            GeoDataFrame(
                geometry=[
                    # Feature within ring
                    # Feature with ring
                    Polygon(
                        shell=[[1, 1], [1, 10], [10, 10], [10, 1], [1, 1]],
                        holes=[[[2, 2], [2, 9], [9, 9], [9, 2], [2, 2]]],
                    ),
                    Polygon(
                        shell=[[3, 3], [3, 8], [8, 8], [8, 3], [3, 3]],
                        holes=[[[4, 4], [4, 7], [7, 7], [7, 4], [4, 4]]],
                    ),
                    ##
                    # Another feature within ring
                    # Feature with ring
                    Polygon(
                        shell=[[11, 11], [11, 19], [19, 19], [19, 11], [11, 11]],
                        holes=[[[12, 12], [12, 18], [18, 18], [18, 12], [12, 12]]],
                    ),
                    # Feature within ring
                    Polygon(
                        shell=[[13, 13], [13, 17], [17, 17], [17, 13], [13, 13]],
                        holes=[[[14, 14], [14, 16], [16, 16], [16, 14], [14, 14]]],
                    ),
                    ##
                    # Regular standalone feature
                    box(1, 11, 9, 19),
                ],
            ),
            GeoSeries(
                [
                    Polygon(
                        shell=[[0, 0], [0, 20], [20, 20], [20, 0]],
                        holes=[
                            [[1, 10], [1, 1], [10, 1], [10, 10], [1, 10]],
                            [[1, 11], [9, 11], [9, 19], [1, 19], [1, 11]],
                            [[19, 19], [11, 19], [11, 11], [19, 11], [19, 19]],
                        ],
                    ),
                ],
            ),
            id="recursive features",
        ),
        pytest.param(
            GeoSeries([box(0, 0, 10, 10), box(20, 0, 30, 10), box(40, 0, 50, 10)]),
            GeoDataFrame(geometry=[box(41, 1, 42, 2), box(1, 1, 2, 2)]),
            GeoSeries(
                [
                    box(0, 0, 10, 10).difference(box(1, 1, 2, 2)),
                    box(20, 0, 30, 10),
                    box(40, 0, 50, 10).difference(box(41, 1, 42, 2)),
                ],
            ),
            id="multiple_geoms_only_some_exteriors",
        ),
        pytest.param(
            GeoSeries([box(0, 0, 5, 5)]),
            GeoDataFrame(geometry=[box(10, 10, 11, 11)]),
            GeoSeries([box(0, 0, 5, 5)]),
            id="no_exteriors_contained",
        ),
        pytest.param(
            GeoSeries([]),
            GeoDataFrame(geometry=[box(1, 1, 2, 2)]),
            GeoSeries([]),
            id="empty",
        ),
    ],
)
def test_perforate_polygons_with_gdf_exteriors(
    input_geoms: GeoSeries,
    gdf: GeoDataFrame,
    expected_geoms: GeoSeries,
):
    assert_geoseries_equal(
        perforate_polygons_with_gdf_exteriors(input_geoms, gdf),
        expected_geoms,
    )


@pytest.mark.parametrize(
    ("input_geometry", "expected_geometry"),
    [
        (
            Polygon(
                shell=[[0, 0, 4.0], [0, 2, 5.5], [2, 2, 6.5], [2, 0, 1.5]],
                holes=[
                    [
                        [0.5, 0.5, 4.0],
                        [0.5, 1, 1.0],
                        [1, 1, 2.3],
                        [1, 0.5, 0.5],
                    ]
                ],
            ),
            MultiPolygon(
                [
                    Polygon(
                        shell=[
                            [0.5, 0.5, 4.0],
                            [0.5, 1, 1.0],
                            [1, 1, 2.3],
                            [1, 0.5, 0.5],
                        ],
                    )
                ]
            ),
        ),
        (
            Polygon(
                shell=[[0, 0], [0, 20], [20, 20], [20, 0]],
                holes=[
                    [
                        [0.5, 0.5],
                        [0.5, 1],
                        [1, 1],
                        [1, 0.5],
                    ],
                    [
                        [6, 6],
                        [6, 8],
                        [8, 8],
                        [8, 6],
                    ],
                ],
            ),
            MultiPolygon(
                [
                    Polygon(
                        shell=[
                            [0.5, 0.5],
                            [0.5, 1],
                            [1, 1],
                            [1, 0.5],
                        ],
                    ),
                    Polygon(
                        shell=[
                            [6, 6],
                            [6, 8],
                            [8, 8],
                            [8, 6],
                        ],
                    ),
                ]
            ),
        ),
        (
            MultiPolygon(
                [
                    Polygon(
                        shell=[[0, 0], [0, 20], [20, 20], [20, 0]],
                        holes=[
                            [[0.5, 0.5], [0.5, 1], [1, 1], [1, 0.5]],
                            [[6.5, 6.5], [6.5, 7.5], [7.5, 7.5], [7.5, 6.5]],
                        ],
                    )
                ]
            ),
            MultiPolygon(
                [
                    Polygon(
                        shell=[[0.5, 0.5], [0.5, 1], [1, 1], [1, 0.5]],
                    ),
                    Polygon(
                        shell=[[6.5, 6.5], [6.5, 7.5], [7.5, 7.5], [7.5, 6.5]],
                    ),
                ]
            ),
        ),
        (
            MultiPolygon(
                [
                    Polygon(
                        shell=[[0, 0], [0, 20], [20, 20], [20, 0]],
                        holes=[
                            [[0.5, 0.5], [0.5, 1], [1, 1], [1, 0.5]],
                        ],
                    ),
                    Polygon(
                        shell=[[100, 100], [100, 110], [110, 110], [110, 100]],
                        holes=[[[105, 105], [105, 106], [106, 106], [106, 105]]],
                    ),
                    box(-10, -10, -5, -5),
                ]
            ),
            MultiPolygon(
                [
                    Polygon(
                        shell=[[0.5, 0.5], [0.5, 1], [1, 1], [1, 0.5]],
                    ),
                    Polygon(
                        shell=[[105, 105], [105, 106], [106, 106], [106, 105]],
                    ),
                ]
            ),
        ),
        (
            Polygon(),
            MultiPolygon(),
        ),
        (
            box(10, 10, 20, 20),
            MultiPolygon(),
        ),
    ],
    ids=[
        "polygon, single ring",
        "polygon, two rings",
        "multipolygon, two rings",
        "multipolygon, three parts",
        "empty polygon",
        "no rings",
    ],
)
def test_extract_interior_rings(
    input_geometry: Polygon | MultiPolygon,
    expected_geometry: MultiPolygon,
):
    assert extract_interior_rings(input_geometry) == expected_geometry


@pytest.mark.parametrize(
    ("geometry", "expected_mean"),
    [
        (Point(0, 0, 1.0), 1.0),
        (MultiPoint([[0, 0, 0], [1.0, 1.0, 1.0]]), 0.5),
        (LineString([[0, 0, 10.0], [1.0, 1.0, 24.0]]), 17.0),
        (
            MultiLineString(
                [
                    LineString(
                        [
                            [0, 0, 10.0],
                            [1.0, 1.0, 24.0],
                        ]
                    ),
                    LineString(
                        [
                            [20.0, 40.0, 5.0],
                            [4.0, 60.0, 2.0],
                        ]
                    ),
                ]
            ),
            10.25,
        ),
        (
            Polygon(
                shell=[
                    [0, 0, 4.0],
                    [0, 2, 5.5],
                    [2, 2, 6.5],
                    [2, 0, 1.5],
                ],
                holes=[
                    [
                        [0.5, 0.5, 4.0],
                        [0.5, 1, 1.0],
                        [1, 1, 2.3],
                        [1, 0.5, 0.5],
                    ]
                ],
            ),
            3.1625,
        ),
        (
            MultiPolygon(
                [
                    Polygon(
                        shell=[
                            [0, 0, 0],
                            [0, 2, 0],
                            [2, 2, 0],
                            [2, 0, 0],
                        ],
                        holes=[
                            [
                                [0.5, 0.5, 0],
                                [0.5, 1, 0],
                                [1, 1, 0],
                                [1, 0.5, 0],
                            ]
                        ],
                    ),
                    Polygon(
                        shell=[
                            [0, 0, 1.0],
                            [0, 2, 2.0],
                            [2, 2, 3.0],
                            [2, 0, 5.0],
                        ],
                        holes=[
                            [
                                [0.5, 0.5, 1.0],
                                [0.5, 1, 9.0],
                                [1, 1, 2.3],
                                [1, 0.5, 4.5],
                            ]
                        ],
                    ),
                ]
            ),
            1.7375,
        ),
        (
            Polygon(
                shell=[
                    [0, 0, 4.0],
                    [0, 2, 5.5],
                    [2, 2, 6.6],
                    [2, 0, 1.0],
                ],
            ),
            4.275,
        ),
        (MultiPoint([[0, 0, -999.999], [1.0, 1.0, 1.0]]), 1.0),
    ],
    ids=[
        "point",
        "multipoint",
        "linestring",
        "multilinestring",
        "polygon",
        "multipolygon",
        "polygon, no hole",
        "nodata value",
    ],
)
def test_mean_z(geometry: BaseGeometry, expected_mean: float):
    assert mean_z(geometry) == expected_mean


@pytest.mark.parametrize(
    ("geom"),
    [
        (Point(0, 0)),
        (LineString([[0, 0], [0, 1]])),
    ],
    ids=[
        "point",
        "linestring",
    ],
)
def test_mean_z_no_z_geometry(geom: BaseGeometry):
    with pytest.raises(
        GeometryTypeError, match="Geometry does not include z coordinate!"
    ):
        mean_z(geom)


def test_mean_z_no_geometrycollection():
    with pytest.raises(
        GeometryTypeError,
        match="mean z calculation not implemented for GeometryCollection",
    ):
        mean_z(GeometryCollection([Point(0, 0, 0), Point(0, 0, 1)]))


@pytest.mark.parametrize(
    ("geom", "expected_dimensions"),
    [
        (box(0, 0, 1, 1), Dimensions(width=1, height=1)),
        (box(0, 1, 2, 2), Dimensions(width=1.0, height=2.0)),
        (
            Polygon(
                [
                    [0, 0],
                    [2, 0],
                    [2, 1],
                    [4, 1],
                    [4, -2],
                    [2, -2],
                    [2, -1],
                    [0, -1],
                    [0, 0],
                ],
            ),
            Dimensions(width=3.0, height=4.0),
        ),
    ],
    ids=[
        "square",
        "rectangle",
        "irregular polygon",
    ],
)
def test_oriented_envelope_dimensions(geom: Polygon, expected_dimensions: Dimensions):
    assert oriented_envelope_dimensions(geom) == expected_dimensions


@pytest.mark.parametrize(
    ("polygon", "expected_elongation"),
    [
        (Polygon([[0, 0], [0, 4], [1, 4], [1, 0], [0, 0]]), 0.25),
        (Polygon([[0, 0], [0, 2], [2, 2], [2, 0], [0, 0]]), 1.0),
        (
            Polygon(
                [
                    [0, 0],
                    [2, 0],
                    [2, 1],
                    [4, 1],
                    [4, -2],
                    [2, -2],
                    [2, -1],
                    [0, -1],
                    [0, 0],
                ]
            ),
            0.75,
        ),
        (Polygon([[0, 0], [0, 19], [1, 19], [1, 0], [0, 0]]), 0.052631579),
    ],
    ids=[
        "elongated",
        "square",
        "irregular shape",
        "very elongated",
    ],
)
def test_elongation(polygon: Polygon, expected_elongation: float):
    assert math.isclose(elongation(polygon), expected_elongation, rel_tol=1e-08)


def test_extract_interior_rings_gdf():
    polygon_with_holes = from_wkt(
        """POLYGON ((0 0, 0 10, 10 10, 10 0, 0 0),
        (2 3, 3 3, 3 2, 2 2, 2 3),
        (4 5, 5 5, 5 4, 4 4, 4 5),
        (7 8, 8 8, 8 7, 7 7, 7 8))"""
    )

    gdf = GeoDataFrame(
        geometry=[polygon_with_holes],
        crs="EPSG:3857",
    )

    extracted_holes = extract_interior_rings_gdf(gdf)

    assert len(extracted_holes.index) == 3
    assert extracted_holes.crs == "EPSG:3857"

    assert extracted_holes.iloc[0].geometry.wkt == "POLYGON ((2 3, 3 3, 3 2, 2 2, 2 3))"
    assert extracted_holes.iloc[1].geometry.wkt == "POLYGON ((4 5, 5 5, 5 4, 4 4, 4 5))"
    assert extracted_holes.iloc[2].geometry.wkt == "POLYGON ((7 8, 8 8, 8 7, 7 7, 7 8))"


@pytest.mark.parametrize(
    ("input_line", "expected_line"),
    [
        (
            LineString(
                [
                    [0, 0],
                    [1, 0],
                    [2, 0],
                    [3, 0],
                ]
            ),
            MultiLineString(
                [
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [2, 0]]),
                    LineString([[2, 0], [3, 0]]),
                ]
            ),
        ),
        (
            MultiLineString(
                [
                    LineString([[0, 0], [1, 0], [2, 0]]),
                    LineString([[4, 4], [5, 4], [6, 4]]),
                ]
            ),
            MultiLineString(
                [
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [2, 0]]),
                    LineString([[4, 4], [5, 4]]),
                    LineString([[5, 4], [6, 4]]),
                ]
            ),
        ),
    ],
    ids=[
        "single linestring",
        "multilinestring",
    ],
)
def test_explode_line(
    input_line: LineString | MultiLineString,
    expected_line: MultiLineString,
):
    assert explode_line(input_line) == expected_line


def test_lines_to_segments():
    lines = GeoSeries(
        [
            from_wkt("LINESTRING (0 0, 0 1)"),
            from_wkt("LINESTRING (10 0, 10 15)"),
            from_wkt("LINESTRING (20 20, 21 21, 22 22, 23 23)"),
        ]
    )

    segments = lines_to_segments(lines)

    assert len(segments) == 5

    assert segments[0].wkt == "LINESTRING (0 0, 0 1)"
    assert segments[1].wkt == "LINESTRING (10 0, 10 15)"
    assert segments[2].wkt == "LINESTRING (20 20, 21 21)"
    assert segments[3].wkt == "LINESTRING (21 21, 22 22)"
    assert segments[4].wkt == "LINESTRING (22 22, 23 23)"

    invalid_series = GeoSeries(
        [
            from_wkt("LINESTRING (0 0, 0 1)"),
            from_wkt("LINESTRING (10 0, 10 15)"),
            from_wkt("LINESTRING (20 20, 21 21, 22 22, 23 23)"),
            from_wkt("POINT (10 10)"),
        ]
    )

    with pytest.raises(GeometryTypeError):
        lines_to_segments(invalid_series)


def test_scale_line_to_length():
    line1 = LineString([(0, 0), (0, 4)])
    scaled_line1 = scale_line_to_length(line1, 4)

    line2 = LineString([(10, 10), (14, 14)])
    scaled_line2 = scale_line_to_length(line2, 10)

    line3 = LineString([(5, 5), (3, -1)])
    scaled_line3 = scale_line_to_length(line3, 13)

    line4 = LineString([(0, 0), (0, 1), (1, 1), (1, 5), (1, 7)])
    scaled_line4 = scale_line_to_length(line4, 2)

    assert scaled_line1.length == 4
    assert scaled_line2.length == 10
    assert scaled_line3.length == 13
    assert scaled_line4.length == 2

    # check with lower precision to help readability
    assert to_wkt(scaled_line1, 3) == "LINESTRING (0 0, 0 4)"
    assert to_wkt(scaled_line2, 3) == "LINESTRING (8.464 8.464, 15.536 15.536)"
    assert to_wkt(scaled_line3, 3) == "LINESTRING (6.055 8.166, 1.945 -4.166)"
    assert (
        to_wkt(scaled_line4, 3)
        == "LINESTRING (0.375 2.625, 0.375 2.875, 0.625 2.875, 0.625 3.875, 0.625 4.375)"
    )


def test_move_to_point():
    line = from_wkt("LINESTRING (10 10, 14 14, 16 16, 19 20)")
    moved_line = move_to_point(line, Point(0, 0))

    point = from_wkt("POINT (10 200)")
    moved_point = move_to_point(point, Point(0, 0))

    poly = from_wkt("POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))")
    moved_poly = move_to_point(poly, Point(0, 0))

    multiline = from_wkt("MULTILINESTRING ((20 21, 21 24), (30 30, 31 31))")
    moved_multiline = move_to_point(multiline, Point(0, 0))

    assert (
        to_wkt(moved_line, 3)
        == "LINESTRING (-4.668 -4.854, -0.668 -0.854, 1.332 1.146, 4.332 5.146)"
    )
    assert to_wkt(moved_point, 3) == "POINT (0 0)"
    assert (
        to_wkt(moved_poly, 3)
        == "POLYGON ((-0.5 -0.5, -0.5 0.5, 0.5 0.5, 0.5 -0.5, -0.5 -0.5))"
    )
    assert (
        to_wkt(moved_multiline, 3)
        == "MULTILINESTRING ((-3.59 -3.972, -2.59 -0.972), (6.41 5.028, 7.41 6.028))"
    )


@pytest.mark.parametrize(
    ("input_line", "extend_to", "extend_from", "tolerance", "expected_line"),
    [
        (
            LineString([[0, 0], [1, 1]]),
            Point(5, 5),
            LineExtendFrom.END,
            0.0,  # tolerance
            LineString([[0, 0], [1, 1], [5, 5]]),  # expected
        ),
        (
            LineString([[0, 0], [1, 1]]),
            Point(150, 150),
            LineExtendFrom.END,
            10.0,  # tolerance
            LineString([[0, 0], [1, 1]]),  # expected
        ),
        (
            LineString([[0, 0], [1, 1]]),
            Point(-1, -1),
            LineExtendFrom.START,
            0.0,  # tolerance
            LineString([[-1, -1], [0, 0], [1, 1]]),  # expected
        ),
        (
            LineString([[0, 0], [1, 0]]),
            Point(0.5, 0.5),
            LineExtendFrom.BOTH,
            0.0,  # tolerance
            LineString([[0, 0], [1, 0], [0.5, 0.5], [0, 0]]),  # expected
        ),
        (
            LineString([[0, 0], [1, 0], [0.5, 0.5], [0, 0]]),
            Point(0.5, 5),
            LineExtendFrom.START,
            0.0,  # tolerance
            LineString(
                [[0, 0], [1, 0], [0.5, 0.5], [0, 0]]
            ),  # expected (shouldn't change)
        ),
        (
            LineString([[0.5, 11], [0.5, 10]]),
            LineString([[0, 0], [1, 0]]),
            LineExtendFrom.END,
            0.0,  # tolerance
            LineString([[0.5, 11], [0.5, 10], [0.5, 0]]),  # expected
        ),
        (
            LineString([[0.5, 11], [0.5, 10]]),
            box(0, 0, 1, -1),
            LineExtendFrom.END,
            0.0,  # tolerance
            LineString([[0.5, 11], [0.5, 10], [0.5, 0]]),  # expected
        ),
        (
            LineString([[0, 0], [1, 0], [1, 1], [0.5, 1]]),
            LineString([[0, -1], [1, -1]]),
            LineExtendFrom.END,
            0.0,  # tolerance
            LineString(
                [[0, 0], [1, 0], [1, 1], [0.5, 1]]
            ),  # expected (shouldn't change)
        ),
        (
            LineString([[0.5, 0.5], [1, 0.5], [1, 0]]),
            Point(0.5, 0.5),
            LineExtendFrom.END,
            0.0,  # tolerance
            LineString([[0.5, 0.5], [1, 0.5], [1, 0], [0.5, 0.5]]),  # expected
        ),
        (
            LineString([[1, 0.5], [1, 0], [0.5, 0.5]]),
            Point(0.5, 0.5),
            LineExtendFrom.START,
            0.0,  # tolerance
            LineString([[0.5, 0.5], [1, 0.5], [1, 0], [0.5, 0.5]]),  # expected
        ),
    ],
    ids=[
        "line_to_point-end-no_tolerance",
        "line_to_point-end-tolerance",
        "line_to_point-start-no_tolerance",
        "line_to_point-both-no_tolerance",
        "linear_ring",
        "line_to_line",
        "line_to_polygon",
        "crosses",
        "extend_to_form_ring-end",
        "extend_to_form_ring-start",
    ],
)
def test_extend_line_to_nearest(
    input_line: LineString,
    extend_to: BaseGeometry,
    extend_from: LineExtendFrom,
    tolerance: float,
    expected_line: LineString,
):
    assert (
        extend_line_to_nearest(
            input_line,
            extend_to,
            extend_from,
            tolerance,
        )
        == expected_line
    )


@pytest.fixture
def assign_nearest_z_source_gdf() -> GeoDataFrame:
    # Corner points of a 3x3 square
    src_points = [
        Point(0.0, 0.0, 1.0),
        Point(3.0, 0.0, 2.0),
        Point(3.0, 3.0, 3.0),
        Point(0.0, 3.0, 4.0),
    ]
    return GeoDataFrame({"id": [1, 2, 3, 4]}, geometry=src_points)


def _coords_df(gdf: GeoDataFrame, include_z: bool = True) -> DataFrame:
    return gdf.get_coordinates(include_z=include_z)


def test_assign_nearest_z_points_overwrite(assign_nearest_z_source_gdf: GeoDataFrame):
    # Define Z for some points to test that pre-existing Zs don't matter
    target_points = [
        Point(1.0, 1.0, 0.0),
        Point(2.0, 1.0, 0.0),
        Point(2.0, 2.0),
        Point(1.0, 2.0),
    ]
    target = GeoDataFrame({"id": [1, 2, 3, 4]}, geometry=target_points)

    expected_points = [
        Point(1.0, 1.0, 1.0),
        Point(2.0, 1.0, 2.0),
        Point(2.0, 2.0, 3.0),
        Point(1.0, 2.0, 4.0),
    ]
    expected = GeoDataFrame({"id": [1, 2, 3, 4]}, geometry=expected_points)

    out = assign_nearest_z(assign_nearest_z_source_gdf, target, overwrite_z=True)
    assert_frame_equal(_coords_df(out), _coords_df(expected))


def test_assign_nearest_z_points_add_only(assign_nearest_z_source_gdf: GeoDataFrame):
    # Define Z for some points to test that pre-existing Zs don't matter
    target_points = [
        Point(1.0, 1.0, 0.0),
        Point(2.0, 1.0, 0.0),
        Point(2.0, 2.0),
        Point(1.0, 2.0),
    ]
    target = GeoDataFrame({"id": [1, 2, 3, 4]}, geometry=target_points)

    expected_points = [
        Point(1.0, 1.0, 0.0),
        Point(2.0, 1.0, 0.0),
        Point(2.0, 2.0, 3.0),
        Point(1.0, 2.0, 4.0),
    ]
    expected = GeoDataFrame({"id": [1, 2, 3, 4]}, geometry=expected_points)

    out = assign_nearest_z(assign_nearest_z_source_gdf, target, overwrite_z=False)
    assert_frame_equal(_coords_df(out), _coords_df(expected))


def test_assign_nearest_z_linestrings_overwrite(
    assign_nearest_z_source_gdf: GeoDataFrame,
):
    target_lines = [
        LineString([Point(1.0, 1.0, 0.0), Point(2.0, 1.0, 0.0)]),
        LineString([Point(2.0, 2.0), Point(1.0, 2.0)]),
    ]
    target = GeoDataFrame({"id": [1, 2]}, geometry=target_lines)

    expected_lines = [
        LineString([(1.0, 1.0, 1.0), (2.0, 1.0, 2.0)]),
        LineString([(2.0, 2.0, 3.0), (1.0, 2.0, 4.0)]),
    ]
    expected = GeoDataFrame({"id": [1, 2]}, geometry=expected_lines)

    out = assign_nearest_z(assign_nearest_z_source_gdf, target, overwrite_z=True)
    assert_frame_equal(_coords_df(out), _coords_df(expected))


def test_assign_nearest_z_linestrings_add_only(
    assign_nearest_z_source_gdf: GeoDataFrame,
):
    target_lines = [
        LineString([(1.0, 1.0), (2.0, 1.0)]),
        LineString([(2.0, 2.0), (1.0, 2.0)]),
    ]
    target = GeoDataFrame({"id": [1, 2]}, geometry=target_lines)

    expected_lines = [
        LineString([(1.0, 1.0, 1.0), (2.0, 1.0, 2.0)]),
        LineString([(2.0, 2.0, 3.0), (1.0, 2.0, 4.0)]),
    ]
    expected = GeoDataFrame({"id": [1, 2]}, geometry=expected_lines)

    out = assign_nearest_z(assign_nearest_z_source_gdf, target, overwrite_z=False)
    assert_frame_equal(_coords_df(out), _coords_df(expected))


def test_assign_nearest_z_polygon_add_only(assign_nearest_z_source_gdf: GeoDataFrame):
    target_polygon = Polygon(
        [(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0), (1.0, 1.0)]
    )
    target = GeoDataFrame({"id": [1]}, geometry=[target_polygon])

    expected_polygon = Polygon(
        [
            (1.0, 1.0, 1.0),
            (2.0, 1.0, 2.0),
            (2.0, 2.0, 3.0),
            (1.0, 2.0, 4.0),
            (1.0, 1.0, 1.0),
        ]
    )
    expected = GeoDataFrame({"id": [1]}, geometry=[expected_polygon])

    out = assign_nearest_z(assign_nearest_z_source_gdf, target, overwrite_z=False)
    assert_frame_equal(_coords_df(out), _coords_df(expected))


def test_assign_nearest_z_polygon_overwrite(assign_nearest_z_source_gdf: GeoDataFrame):
    target_polygon = Polygon(
        [
            (1.0, 1.0, 0.0),
            (2.0, 1.0, 0.0),
            (2.0, 2.0, 0.0),
            (1.0, 2.0, 0.0),
            (1.0, 1.0, 0.0),
        ]
    )
    target = GeoDataFrame({"id": [1]}, geometry=[target_polygon])

    expected_polygon = Polygon(
        [
            (1.0, 1.0, 1.0),
            (2.0, 1.0, 2.0),
            (2.0, 2.0, 3.0),
            (1.0, 2.0, 4.0),
            (1.0, 1.0, 1.0),
        ]
    )
    expected = GeoDataFrame({"id": [1]}, geometry=[expected_polygon])

    out = assign_nearest_z(assign_nearest_z_source_gdf, target, overwrite_z=True)
    assert_frame_equal(_coords_df(out), _coords_df(expected))


def test_assign_z_from_attribute_points():
    gdf = GeoDataFrame(
        {"elevation": [1.0, 2.0, 3.0]},
        geometry=[Point(0.0, 0.0), Point(1.0, 0.0), Point(1.0, 1.0)],
    )
    expected = GeoDataFrame(
        {"elevation": [1.0, 2.0, 3.0]},
        geometry=[Point(0.0, 0.0, 1.0), Point(1.0, 0.0, 2.0), Point(1.0, 1.0, 3.0)],
    )
    out = assign_z_from_attribute(gdf, "elevation")
    assert_frame_equal(_coords_df(out), _coords_df(expected))


def test_assign_z_from_attribute_points_has_nan():
    gdf = GeoDataFrame(
        {"elevation": [np.nan, 2.0, 3.0]},
        geometry=[Point(0.0, 0.0), Point(1.0, 0.0), Point(1.0, 1.0)],
    )
    expected = GeoDataFrame(
        {"elevation": [np.nan, 2.0, 3.0]},
        geometry=[Point(0.0, 0.0, -1.0), Point(1.0, 0.0, 2.0), Point(1.0, 1.0, 3.0)],
    )
    out = assign_z_from_attribute(gdf, "elevation")
    assert_frame_equal(_coords_df(out), _coords_df(expected))


def test_assign_z_from_attribute_linestrings():
    gdf = GeoDataFrame(
        {"elevation": [10.0, 20.0]},
        geometry=[
            LineString([(0.0, 0.0), (1.0, 0.0)]),
            LineString([(1.0, 1.0), (2.0, 1.0)]),
        ],
    )
    expected = GeoDataFrame(
        {"elevation": [10.0, 20.0]},
        geometry=[
            LineString([(0.0, 0.0, 10.0), (1.0, 0.0, 10.0)]),
            LineString([(1.0, 1.0, 20.0), (2.0, 1.0, 20.0)]),
        ],
    )
    out = assign_z_from_attribute(gdf, "elevation")
    assert_frame_equal(_coords_df(out), _coords_df(expected))


def test_assign_z_from_attribute_overwrite():
    gdf = GeoDataFrame(
        {"elevation": [5.0, 10.0]},
        geometry=[
            Point(0.0, 0.0, 99.0),
            Point(1.0, 0.0, 99.0),
        ],
    )
    expected = GeoDataFrame(
        {"elevation": [5.0, 10.0]},
        geometry=[Point(0.0, 0.0, 5.0), Point(1.0, 0.0, 10.0)],
    )
    out = assign_z_from_attribute(gdf, "elevation", overwrite_z=True)
    assert_frame_equal(_coords_df(out), _coords_df(expected))


def test_assign_z_from_attribute_no_overwrite():
    gdf = GeoDataFrame(
        {"elevation": [5.0, 10.0]},
        geometry=[
            Point(0.0, 0.0, 99.0),
            Point(1.0, 0.0),
        ],
    )
    expected = GeoDataFrame(
        {"elevation": [5.0, 10.0]},
        geometry=[Point(0.0, 0.0, 99.0), Point(1.0, 0.0, 10.0)],
    )
    out = assign_z_from_attribute(gdf, "elevation", overwrite_z=False)
    assert_frame_equal(_coords_df(out), _coords_df(expected))


def test_assign_z_from_attribute_multilinestring():
    gdf = GeoDataFrame(
        {"elevation": [15.0]},
        geometry=[
            MultiLineString(
                [
                    [(0.0, 0.0), (1.0, 0.0)],
                    [(1.0, 1.0), (2.0, 1.0)],
                ]
            )
        ],
    )
    expected = GeoDataFrame(
        {"elevation": [15.0]},
        geometry=[
            MultiLineString(
                [
                    [(0.0, 0.0, 15.0), (1.0, 0.0, 15.0)],
                    [(1.0, 1.0, 15.0), (2.0, 1.0, 15.0)],
                ]
            )
        ],
    )
    out = assign_z_from_attribute(gdf, "elevation")
    assert_frame_equal(_coords_df(out), _coords_df(expected))


@pytest.mark.parametrize(
    ("input_polygon", "expected_length", "exterior_only"),
    [
        (box(0, 0, 10, 200), 190.0, False),
        (box(0, 0, 10, 200), 190.0, True),
        (
            Polygon(
                shell=[
                    [0, 0],
                    [50, 0],
                    [50, 200],
                    [0, 200],
                    [0, 0],
                ],
                holes=[
                    [
                        [10, 10],
                        [40, 10],
                        [40, 190],
                        [10, 190],
                        [10, 10],
                    ]
                ],
            ),
            460.0,
            False,
        ),
        (
            Polygon(
                shell=[
                    [0, 0],
                    [10, 0],
                    [10, 200],
                    [0, 200],
                    [0, 0],
                ],
                holes=[
                    [
                        [1, 1],
                        [9, 1],
                        [9, 199],
                        [1, 199],
                        [1, 1],
                    ]
                ],
            ),
            190.0,
            True,
        ),
        (
            Polygon(),
            0.0,
            True,
        ),
    ],
    ids=[
        "polygon_no_holes_no_exterior_only",
        "polygon_no_holes_exterior_only",
        "polygon_holes_no_exterior_only",
        "polygon_holes_exterior_only",
        "empty_polygon",
    ],
)
def test_centerline_length(
    input_polygon: Polygon,
    expected_length: float,
    exterior_only: bool,
):
    assert (
        centerline_length(input_polygon, exterior_only=exterior_only) == expected_length
    )


@pytest.mark.parametrize(
    ("input_geometry", "expected_geometry", "size_function"),
    [
        (
            MultiLineString(
                [
                    LineString([[0, 0], [0, 1]]),
                    LineString([[50, 50], [1000, 50]]),
                ]
            ),
            LineString([[50, 50], [1000, 50]]),
            None,
        ),
        (
            MultiPolygon(
                [
                    box(0, 0, 1, 1),
                    box(0, 0, 2, 2),
                ]
            ),
            box(0, 0, 2, 2),
            None,
        ),
        (
            MultiPolygon(
                [
                    box(0, 0, 10, 10),
                    box(20, 0, 21, 20),  # smaller area, larger perimeter
                ]
            ),
            box(20, 0, 21, 20),
            length,
        ),
        (
            box(0, 0, 10, 10),
            box(0, 0, 10, 10),
            None,
        ),
    ],
    ids=[
        "multiline_default_size_function",
        "multipoly_default_size_function",
        "multipoly_different_size_function",
        "single_poly",
    ],
)
def test_largest_part(
    input_geometry: BaseMultipartGeometry,
    expected_geometry: BaseGeometry,
    size_function: Callable[[BaseGeometry], float] | None,
):
    assert (
        largest_part(input_geometry, size_function=size_function) == expected_geometry
    )


@pytest.mark.parametrize(
    ("geom", "error", "match"),
    [
        (MultiPoint(), TypeError, re.escape("Can't reduce (Multi)Point to largest.")),
        (Point(), TypeError, re.escape("Can't reduce (Multi)Point to largest.")),
        (
            GeometryCollection(),
            NotImplementedError,
            re.escape("Not implemented for geometry collection."),
        ),
    ],
    ids=[
        "type_error_mp",
        "type_error_point",
        "notimplemented",
    ],
)
def test_largest_part_raises(
    geom: BaseGeometry,
    error: type[Exception],
    match: str,
):
    with pytest.raises(error, match=match):
        largest_part(geom)


@pytest.mark.parametrize(
    ("input_geometry", "threshold", "expected_geometry", "size_function"),
    [
        (
            MultiLineString(
                [
                    LineString([[0, 0], [0, 1]]),
                    LineString([[50, 50], [1000, 50]]),
                ]
            ),
            50,
            MultiLineString(
                [
                    LineString([[50, 50], [1000, 50]]),
                ]
            ),
            None,
        ),
        (
            MultiPolygon(
                [
                    box(0, 0, 1, 1),
                    box(0, 0, 2, 2),
                ]
            ),
            1.5,
            MultiPolygon([box(0, 0, 2, 2)]),
            None,
        ),
        (
            MultiPolygon(
                [
                    box(0, 0, 10, 10),
                    box(20, 0, 21, 20),  # smaller area, larger perimeter
                ]
            ),
            40.5,
            MultiPolygon([box(20, 0, 21, 20)]),
            length,
        ),
        (
            box(0, 0, 1, 1),
            0.5,
            box(0, 0, 1, 1),
            None,
        ),
        (
            box(0, 0, 1, 1),
            5,
            Polygon(),
            None,
        ),
        (
            LineString([[0, 0], [0, 1]]),
            0.5,
            LineString([[0, 0], [0, 1]]),
            None,
        ),
        (
            LineString([[0, 0], [0, 1]]),
            5,
            LineString(),
            None,
        ),
    ],
    ids=[
        "multiline, default size function",
        "multipoly, default size function",
        "multipoly, different size function",
        "single poly, over threshold",
        "single poly, under threshold",
        "single line, over threshold",
        "single line, under threshold",
    ],
)
def test_remove_small_parts(
    input_geometry: BaseGeometry,
    threshold: float,
    expected_geometry: BaseGeometry,
    size_function: Callable[[BaseGeometry], float] | None,
):
    assert (
        remove_small_parts(
            input_geometry,
            threshold,
            size_function=size_function,
        )
        == expected_geometry
    )


@pytest.mark.parametrize(
    ("line", "mask", "thinness_threshold", "expected"),
    [
        (
            LineString([[0, 0], [1, 0], [2, 0], [3, 0]]),
            unary_union(
                [
                    box(0, -0.5, 1, 0.5),
                    box(1, -1, 2, 1),
                    box(2, -0.25, 3, 0.25),
                ]
            ),
            0.75,
            LineString([[2, 0], [3, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0], [2, 0], [3, 0]]),
            unary_union(
                [
                    box(0, -0.5, 1, 0.5),
                    box(1, -0.25, 2, 0.25),
                    box(2, -0.25, 3, 0.25),
                ]
            ),
            0.75,
            LineString([[1, 0], [2, 0], [3, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0], [2, 0], [3, 0]]),
            unary_union(
                [
                    box(0, -0.25, 1, 0.25),
                    box(1, -0.5, 2, 0.5),
                    box(2, -0.25, 3, 0.25),
                ]
            ),
            0.75,
            MultiLineString(
                [
                    LineString([[0, 0], [1, 0]]),
                    LineString([[2, 0], [3, 0]]),
                ]
            ),
        ),
    ],
    ids=[
        "keep one segment",
        "keep two segments",
        "keep disjoint segments",
    ],
)
def test_remove_line_segments_at_wide_sections(
    line: LineString | MultiLineString,
    mask: Polygon | MultiPolygon,
    thinness_threshold: float,
    expected: LineString | MultiLineString,
):
    assert (
        remove_line_segments_at_wide_sections(
            line,
            mask,
            thinness_threshold,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (
            LineString([[1, 0], [0, 0]]),
            90.0,
        ),
        (
            LineString([[1, 1], [0, 0]]),
            45.0,
        ),
        (
            LineString([[0, 1], [0, 0]]),
            0.0,
        ),
        (
            LineString([[-1, 1], [0, 0]]),
            315.0,
        ),
        (
            LineString([[-1, 0], [0, 0]]),
            270.0,
        ),
        (
            LineString([[-1, -1], [0, 0]]),
            225.0,
        ),
        (
            LineString([[0, -1], [0, 0]]),
            180.0,
        ),
        (
            LineString([[1, -1], [0, 0]]),
            135.0,
        ),
        (
            LineString([[600, 500], [500, 500]]),
            90.0,
        ),
        (
            LineString([[600, 500, 100], [500, 500, 24]]),
            90.0,
        ),
    ],
    ids=[
        "90 degrees",
        "45 degrees",
        "0 degrees",
        "315 degrees",
        "270 degrees",
        "215 degrees",
        "180 degrees",
        "135 degrees",
        "90 degrees, different location and scale",
        "segment with Z",
    ],
)
def test_segment_bearing(geom: LineString, expected: float):
    assert segment_bearing(geom) == expected


@pytest.mark.parametrize(
    ("geom", "msg"),
    [
        (
            LineString([[1, 0], [0, 0], [-1, 0]]),
            "Input geometry must have two vertexes",
        ),
        (
            LineString(),
            "Input geometry must have two vertexes",
        ),
        (
            LineString([[0, 0], [0, 0]]),
            "Segment has duplicate vertexes.",
        ),
    ],
    ids=[
        "empty",
        "three vertices",
        "duplicate",
    ],
)
def test_segment_bearing_raises(geom: LineString, msg: str):
    with pytest.raises(GeometryOperationError, match=re.escape(msg)):
        segment_bearing(geom)


@pytest.mark.parametrize(
    ("geom", "method", "expected"),
    [
        (
            Point(0, 0, 1),
            "min",
            Point(0, 0, 1),
        ),
        (
            MultiPoint(
                [
                    Point(0, 0, 1),
                    Point(2, 2, 2),
                    Point(2, 4, 6),
                ]
            ),
            "min",
            MultiPoint(
                [
                    Point(0, 0, 1),
                    Point(2, 2, 1),
                    Point(2, 4, 1),
                ]
            ),
        ),
        (
            LineString([[0, 0, 1], [1, 0, 0]]),
            "min",
            LineString([[0, 0, 0], [1, 0, 0]]),
        ),
        (
            MultiLineString(
                [
                    LineString([[0, 0, 1], [1, 0, 0]]),
                    LineString([[5, 5, 10], [6, 6, 12]]),
                ]
            ),
            "max",
            MultiLineString(
                [
                    LineString([[0, 0, 12], [1, 0, 12]]),
                    LineString([[5, 5, 12], [6, 6, 12]]),
                ]
            ),
        ),
        (
            Polygon([[0, 0, 0], [1, 0, 1], [1, 1, 2], [0, 1, 3]]),
            "max",
            Polygon([[0, 0, 3], [1, 0, 3], [1, 1, 3], [0, 1, 3]]),
        ),
        (
            Polygon(
                shell=[[0, 0, 0], [1, 0, 1], [1, 1, 2], [0, 1, 3]],
                holes=[
                    [
                        [0.25, 0.25, 4],
                        [0.75, 0.25, 5],
                        [0.75, 0.75, 6],
                        [0.25, 0.75, 7],
                    ]
                ],
            ),
            "max",
            Polygon(
                shell=[[0, 0, 7], [1, 0, 7], [1, 1, 7], [0, 1, 7]],
                holes=[
                    [
                        [0.25, 0.25, 7],
                        [0.75, 0.25, 7],
                        [0.75, 0.75, 7],
                        [0.25, 0.75, 7],
                    ]
                ],
            ),
        ),
        (
            MultiPolygon(
                [
                    Polygon(
                        [
                            [0, 0, 0],
                            [1, 0, 1],
                            [1, 1, 2],
                            [0, 1, 3],
                        ]
                    ),
                    Polygon(
                        [
                            [10, 10, 3],
                            [11, 10, 4],
                            [11, 11, 5],
                            [10, 11, 6],
                        ]
                    ),
                ]
            ),
            "max",
            MultiPolygon(
                [
                    Polygon(
                        [
                            [0, 0, 6],
                            [1, 0, 6],
                            [1, 1, 6],
                            [0, 1, 6],
                        ]
                    ),
                    Polygon(
                        [
                            [10, 10, 6],
                            [11, 10, 6],
                            [11, 11, 6],
                            [10, 11, 6],
                        ]
                    ),
                ]
            ),
        ),
        (
            LinearRing([[0, 0, 0], [1, 0, 1], [1, 1, 2], [0, 1, 3]]),
            "min",
            LinearRing([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]),
        ),
        (
            LinearRing([[0, 0], [1, 0], [1, 1], [0, 1]]),
            "min",
            LinearRing([[0, 0], [1, 0], [1, 1], [0, 1]]),
        ),
    ],
    ids=[
        "point",
        "multipoint",
        "linestring",
        "multilinestring",
        "polygon",
        "polygon_with_hole",
        "multipolygon",
        "linearring",
        "2d",
    ],
)
def test_equalize_z(
    geom: BaseGeometry,
    method: Literal["min", "max"],
    expected: BaseGeometry,
):
    assert equalize_z(geom, method=method) == expected


def test_equalize_z_raises():
    with pytest.raises(
        NotImplementedError,
        match=re.escape("Function not implemented for geom type: GeometryCollection"),
    ):
        equalize_z(GeometryCollection([Point(0, 0, 1)]), method="min")


@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (
            box(0, 0, 1, 1),
            MultiLineString(
                [
                    box(0, 0, 1, 1).exterior,
                ]
            ),
        ),
        (
            Polygon(
                shell=box(-2, -2, 2, 2).exterior.coords,
                holes=[
                    box(0, 0, 1, 1).exterior.coords,
                ],
            ),
            MultiLineString(
                [
                    box(-2, -2, 2, 2).exterior,
                    box(0, 0, 1, 1).exterior,
                ]
            ),
        ),
        (
            Polygon(
                shell=box(-20, -20, 20, 20).exterior.coords,
                holes=[
                    box(0, 0, 1, 1).exterior.coords,
                    box(5, 5, 8, 8).exterior.coords,
                ],
            ),
            MultiLineString(
                [
                    box(-20, -20, 20, 20).exterior,
                    box(0, 0, 1, 1).exterior,
                    box(5, 5, 8, 8).exterior,
                ]
            ),
        ),
        (
            MultiPolygon(
                [
                    box(0, 0, 1, 1),
                ]
            ),
            MultiLineString(
                [
                    box(0, 0, 1, 1).exterior,
                ]
            ),
        ),
        (
            MultiPolygon(
                [
                    box(0, 0, 1, 1),
                    box(5, 5, 6, 6),
                ]
            ),
            MultiLineString(
                [
                    box(0, 0, 1, 1).exterior,
                    box(5, 5, 6, 6).exterior,
                ]
            ),
        ),
        (
            MultiPolygon(
                [
                    Polygon(
                        shell=box(-20, -20, 20, 20).exterior.coords,
                        holes=[
                            box(0, 0, 1, 1).exterior.coords,
                        ],
                    ),
                    Polygon(
                        shell=box(50, 50, 60, 60).exterior.coords,
                        holes=[
                            box(55, 55, 57, 57).exterior.coords,
                        ],
                    ),
                ]
            ),
            MultiLineString(
                [
                    box(-20, -20, 20, 20).exterior.coords,
                    box(0, 0, 1, 1).exterior.coords,
                    box(50, 50, 60, 60).exterior.coords,
                    box(55, 55, 57, 57).exterior.coords,
                ]
            ),
        ),
    ],
    ids=[
        "single_polygon_no_holes",
        "single_polygon_one_hole",
        "single_polygon_multiple_holes",
        "multipolygon_single_part",
        "multipolygon_multiple_parts",
        "multipolygon_with_holes",
    ],
)
def test_polygon_rings_to_multilinestring(
    geom: Polygon | MultiPolygon,
    expected: MultiLineString,
):
    assert polygon_rings_to_multilinestring(geom) == expected


@pytest.mark.parametrize(
    ("geom", "split_with", "expected"),
    [
        (  # split_line_with_point_at_segment
            LineString([[0, 0], [1, 0]]),
            Point(0.5, 0),
            MultiLineString(
                [
                    LineString([[0, 0], [0.5, 0]]),
                    LineString([[0.5, 0], [1, 0]]),
                ]
            ),
        ),
        (  # split_line_with_line_at_segment
            LineString([[0, 0], [1, 0]]),
            LineString([[0.5, -1], [0.5, 1]]),
            MultiLineString(
                [
                    LineString([[0, 0], [0.5, 0]]),
                    LineString([[0.5, 0], [1, 0]]),
                ]
            ),
        ),
        (  # split_line_with_line_at_vertex
            LineString([[0, 0], [0.5, 0], [1, 0]]),
            LineString([[0.5, -1], [0.5, 1]]),
            MultiLineString(
                [
                    LineString([[0, 0], [0.5, 0]]),
                    LineString([[0.5, 0], [1, 0]]),
                ]
            ),
        ),
        (  # split_ring_with_single_point_at_segment_no_change
            LineString([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]),
            Point(0.5, 0),
            MultiLineString(
                [
                    LineString([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]),
                ]
            ),
        ),
        (  # split_ring_with_line_at_segment
            LineString([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]),
            LineString([[0.5, -5], [0.5, 5]]),
            MultiLineString(
                [
                    LineString([[0.5, 1], [0, 1], [0, 0], [0.5, 0]]),
                    LineString([[0.5, 0], [1, 0], [1, 1], [0.5, 1]]),
                ]
            ),
        ),
        (  # split_ring_with_line_at_vertexes
            LineString([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]),
            LineString([[-5, -5], [5, 5]]),
            MultiLineString(
                [
                    LineString([[0, 0], [1, 0], [1, 1]]),
                    LineString([[1, 1], [0, 1], [0, 0]]),
                ]
            ),
        ),
        (  # split_ring_with_polygon_at_segment
            LineString([[0, 0], [10, 0]]),
            box(2, -2, 6, 6),
            MultiLineString(
                [
                    LineString([[0, 0], [2, 0]]),
                    LineString([[2, 0], [6, 0]]),
                    LineString([[6, 0], [10, 0]]),
                ]
            ),
        ),
    ],
    ids=[
        "split_line_with_point_at_segment",
        "split_line_with_line_at_segment",
        "split_line_with_line_at_vertex",
        "split_ring_with_single_point_at_segment_no_change",
        "split_ring_with_line_at_segment",
        "split_ring_with_line_at_vertexes",
        "split_ring_with_polygon_at_segment",
    ],
)
def test_split_linear_geometry(
    geom: LineString | LinearRing,
    split_with: BaseGeometry,
    expected: MultiLineString,
):
    assert split_linear_geometry(geom, split_with) == expected


@pytest.mark.parametrize(
    ("line", "distance", "expected"),
    [
        (LineString([[0, 0], [1, 0]]), 10, Point(11, 0)),
        (LineString([[0, 0], [1, 0]]), -10, Point(-10, 0)),
        (LineString([[0, 0], [1, 1]]), -1.5, Point(-1.0606, -1.0606)),
    ],
    ids=[
        "from_end",
        "from_start",
        "diagonal",
    ],
)
def test_point_on_line(
    line: LineString,
    distance: float,
    expected: Point,
):
    assert equals_exact(point_on_line(line, distance), expected, tolerance=0.5)


def test_point_on_line_raises():
    with pytest.raises(ValueError, match=re.escape("Line must only have two vertices")):
        point_on_line(
            LineString([[0, 0], [1, 0], [2, 0]]),
            10,
        )


@pytest.mark.parametrize(
    ("line", "extend_by", "extend_from", "expected"),
    [
        (
            LineString([[0, 0], [1, 0]]),
            1.0,
            LineExtendFrom.END,
            LineString([[0, 0], [1, 0], [2, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0]]),
            1.0,
            LineExtendFrom.START,
            LineString([[-1, 0], [0, 0], [1, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0]]),
            1.0,
            LineExtendFrom.BOTH,
            LineString([[-1, 0], [0, 0], [1, 0], [2, 0]]),
        ),
    ],
    ids=[
        "end",
        "start",
        "both",
    ],
)
def test_extend_line_by(
    line: LineString,
    extend_by: float,
    extend_from: LineExtendFrom,
    expected: LineString,
):
    assert extend_line_by(line, extend_by, extend_from) == expected


def test_extend_line_by_raises():
    with pytest.raises(
        ValueError, match=re.escape("Extension distance must be above zero.")
    ):
        extend_line_by(
            LineString(),
            -10,
            extend_from=LineExtendFrom.START,
        )

    with pytest.raises(
        GeometryOperationError, match=re.escape("Can't extend line with no length.")
    ):
        extend_line_by(
            LineString(),
            10,
            extend_from=LineExtendFrom.START,
        )


@pytest.mark.parametrize(
    ("geom", "vertex", "index", "expected"),
    [
        (
            LineString([[0, 0], [1, 0]]),
            Point(0.5, 0),
            1,
            LineString([[0, 0], [0.5, 0], [1, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0]]),
            Point(2.0, 0),
            2,
            LineString([[0, 0], [1, 0], [2, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0], [1, 1], [2, 3]]),
            Point(1.75, 3),
            3,
            LineString([[0, 0], [1, 0], [1, 1], [1.75, 3], [2, 3]]),
        ),
        (
            LineString([[0, 0], [1, 0]]),
            Point(0.5, 0, 5),
            1,
            LineString([[0, 0], [0.5, 0], [1, 0]]),
        ),
        (
            LineString([[0, 0, 1], [1, 0, 2]]),
            Point(0.5, 0, 5),
            1,
            LineString([[0, 0, 1], [0.5, 0, 5], [1, 0, 2]]),
        ),
        (
            LineString([[0, 0, 1], [1, 0, 2]]),
            Point(0.5, 0),
            1,
            LineString([[0, 0, 1], [0.5, 0, 1.5], [1, 0, 2]]),
        ),
        (
            LineString([[0, 0, 1], [1, 0, 2]]),
            Point(0.5, 0),
            0,
            LineString([[0.5, 0, 1], [0, 0, 1], [1, 0, 2]]),
        ),
        (
            LineString([[0, 0, 1], [1, 0, 2]]),
            Point(1, 1),
            2,
            LineString([[0, 0, 1], [1, 0, 2], [1, 1, 2]]),
        ),
        (
            LineString([[0, 0], [1, 0]]),
            Point(1, 1),
            -1,
            LineString([[0, 0], [1, 0], [1, 1]]),
        ),
        (
            LineString([[0, 0], [1, 0]]),
            Point(1, 1),
            -2,
            LineString([[0, 0], [1, 1], [1, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0]]),
            Point(1, 1),
            -3,
            LineString([[1, 1], [0, 0], [1, 0]]),
        ),
    ],
    ids=[
        "one_segment",
        "at_end",
        "multiple_segments",
        "vertex_has_z_line_does_not",
        "vertex_has_z_so_does_line",
        "line_has_z_vertex_does_not",
        "line_has_z_vertex_does_not_start",
        "line_has_z_vertex_does_not_end",
        "insert_with_negative_index",
        "insert_with_negative_index_2",
        "insert_with_negative_index_3",
    ],
)
def test_insert_vertex(
    geom: LineString,
    vertex: Point,
    index: int,
    expected: LineString,
):
    assert insert_vertex(geom, vertex, index) == expected


@pytest.mark.parametrize(
    ("geom", "point", "expected"),
    [
        (
            LineString([[0, 0], [1, 0]]),
            Point(0.50, 0),
            LineString([[0, 0], [0.5, 0], [1, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0], [2, 0]]),
            Point(0.50, 0),
            LineString([[0, 0], [0.5, 0], [1, 0], [2, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0], [2, 0]]),
            Point(1.5, 0),
            LineString([[0, 0], [1, 0], [1.5, 0], [2, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0], [2, 0], [2, 1], [2, 2]]),
            Point(2.0, 0.5),
            LineString([[0, 0], [1, 0], [2, 0], [2.0, 0.5], [2, 1], [2, 2]]),
        ),
        (
            LineString([[0, 0], [1, 0], [2, 0], [2, 1], [2, 2]]),
            Point(2.0, 1.25),
            LineString([[0, 0], [1, 0], [2, 0], [2, 1], [2.0, 1.25], [2, 2]]),
        ),
        (
            LineString([[2, 2], [2, 1], [2, 0], [1, 0], [0, 0]]),
            Point(2.0, 1.25),
            LineString([[2, 2], [2.0, 1.25], [2, 1], [2, 0], [1, 0], [0, 0]]),
        ),
        (
            LineString([[1, 0], [0, 0]]),
            Point(0.50, 0),
            LineString([[1, 0], [0.5, 0], [0, 0]]),
        ),
        (
            LineString([[1, 0], [0, 0]]),
            Point(0.20, 0),
            LineString([[1, 0], [0.2, 0], [0, 0]]),
        ),
        (
            LineString([[1, 0], [0, 0]]),
            Point(0.20, 0, 5),
            LineString([[1, 0], [0.2, 0], [0, 0]]),
        ),
        (
            LineString([[1, 0, 1], [0, 0, 1]]),
            Point(0.20, 0, 5),
            LineString([[1, 0, 1], [0.2, 0, 5], [0, 0, 1]]),
        ),
        (
            LineString([[1, 0], [0, 0]]),
            Point(1, 0),
            LineString([[1, 0], [0, 0]]),
        ),
        (
            LineString([[1, 0], [0, 0]]),
            Point(5, 5),
            LineString([[1, 0], [0, 0]]),
        ),
    ],
    ids=[
        "one_segment",
        "two_segments_add_to_first",
        "two_segments_add_to_second",
        "four_segments_add_to_third",
        "four_segments_add_to_last",
        "four_segments_add_to_last_reversed",
        "one_segment_reversed",
        "one_segment_reversed_not_exactly_in_middle",
        "z_in_point_not_in_geom",
        "z_in_point_and_in_geom",
        "at_vertex",
        "not_within",
    ],
)
def test_add_topological_point(
    geom: LineString,
    point: Point,
    expected: LineString,
):
    assert add_topological_point(geom, point) == expected


@pytest.mark.parametrize(
    ("geom", "points", "expected"),
    [
        (
            LineString([[0, 0], [1, 0]]),
            [Point(0.50, 0)],
            LineString([[0, 0], [0.5, 0], [1, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0]]),
            [Point(0.50, 0), Point(0.1234, 0)],
            LineString([[0, 0], [0.1234, 0], [0.5, 0], [1, 0]]),
        ),
        (
            LineString([[2, 2], [2, 1], [2, 0], [1, 0], [0, 0]]),
            [Point(0.5, 0), Point(2, 1.26), Point(2, 2), Point(2, 1.789)],
            LineString(
                [
                    [2, 2],
                    [2.0, 1.789],
                    [2, 1.26],
                    [2, 1],
                    [2, 0],
                    [1, 0],
                    [0.5, 0],
                    [0, 0],
                ]
            ),
        ),
    ],
    ids=[
        "one_point",
        "two_points",
        "many_points_to_different_segments",
    ],
)
def test_add_topological_points(
    geom: LineString,
    points: list[Point],
    expected: LineString,
):
    assert add_topological_points(geom, points) == expected


@pytest.mark.parametrize(
    ("point", "snap_to", "tolerance", "z_behavior", "expected"),
    [
        (Point(0, 0.01), LineString([[0, 0], [1, 0]]), 0, "inherit", Point(0, 0)),
        (Point(0, 2), LineString([[0, 0], [1, 0]]), 1, "inherit", Point(0, 2)),
        (Point(0, 2), LineString([[0, 0], [1, 0]]), 3, "inherit", Point(0, 0)),
        (Point(0, 0.01), box(0, 0, 1, -1), 0, "inherit", Point(0, 0)),
        (Point(0, 0), Point(1, 1), 0, "inherit", Point(1, 1)),
        (Point(0, 0, 5), Point(1, 1), 0, "inherit", Point(1, 1, 5)),
        (Point(0, 0, 5), Point(1, 1), 0, "exclude", Point(1, 1)),
    ],
    ids=[
        "snap_to_line",
        "outside_tolerance",
        "within_tolerance",
        "snap_to_polygon",
        "snap_to_point",
        "z_inherit",
        "z_exclude",
    ],
)
def test_snap_to_closest_vertex_or_segment(
    point: Point,
    snap_to: BaseGeometry,
    tolerance: float,
    z_behavior: Literal["inherit", "exclude"],
    expected: Point,
):
    assert (
        snap_to_closest_vertex_or_segment(
            point,
            snap_to,
            tolerance,
            z_behavior,
        )
        == expected
    )


def test_add_topological_point_raises():
    with pytest.raises(ValueError, match=r"Tolerance should be 0 or above."):
        add_topological_point(
            LineString(),
            Point(),
            -1,
        )


def test_add_topological_points_raises():
    with pytest.raises(ValueError, match=r"Tolerance should be 0 or above."):
        add_topological_points(
            LineString(),
            [Point()],
            -1,
        )


@pytest.mark.parametrize(
    ("geom", "tolerance", "keep_cords", "expected"),
    [
        (
            LineString(
                [
                    [0, 0],
                    [5, 0],
                    [10, 2],
                    [15, 0],
                    [20, 4],
                    [25, 8],
                    [20, 10],
                    [20, 15],
                    [24, 20],
                ]
            ),
            2,
            set(),
            LineString(
                [
                    [0, 0],
                    [15, 0],
                    [25, 8],
                    [20, 10],
                    [24, 20],
                ]
            ),
        ),
        (
            LineString(
                [
                    [0, 0],
                    [5, 0],
                    [10, 2],
                    [15, 0],
                    [20, 4],
                    [25, 8],
                    [20, 10],
                    [20, 15],
                    [24, 20],
                ]
            ),
            2,
            {Point(-5, -5)},
            LineString(
                [
                    [0, 0],
                    [15, 0],
                    [25, 8],
                    [20, 10],
                    [24, 20],
                ]
            ),
        ),
        (
            LineString(
                [
                    [0, 0],
                    [5, 0],
                    [10, 2],
                    [15, 0],
                    [20, 4],
                    [25, 8],
                    [20, 10],
                    [20, 15],
                    [24, 20],
                ]
            ),
            2,
            {
                Point(5, 0),
                Point(10, 2),
            },
            LineString(
                [
                    [0, 0],
                    [5, 0],
                    [10, 2],
                    [15, 0],
                    [25, 8],
                    [20, 10],
                    [24, 20],
                ]
            ),
        ),
    ],
    ids=[
        "no_keep_cords",
        "keep_cord_not_in_line",
        "has_keep_coords",
    ],
)
def test_ramer_douglas_peucker_simplify_keep_coords(
    geom: LineString,
    tolerance: float,
    keep_cords: set[Point],
    expected: LineString,
):
    assert (
        ramer_douglas_peucker_simplify_keep_coords(
            geom,
            tolerance,
            keep_cords,
        )
        == expected
    )


@pytest.mark.parametrize(
    (
        "line",
        "distances",
        "expected_geometries",
    ),
    [
        (
            LineString(
                [
                    [0, 0],
                    [10, 0],
                ]
            ),
            [5],
            [
                LineString([[0, 0], [5, 0]]),
                LineString([[5, 0], [10, 0]]),
            ],
        ),
        (
            LineString(
                [
                    [0, 0],
                    [5, 0],
                    [10, 0],
                ]
            ),
            [5],
            [
                LineString([[0, 0], [5, 0]]),
                LineString([[5, 0], [10, 0]]),
            ],
        ),
        (
            LineString(
                [
                    [0, 0],
                    [10, 0],
                ]
            ),
            [2, 7],
            [
                LineString([[0, 0], [2, 0]]),
                LineString([[2, 0], [7, 0]]),
                LineString([[7, 0], [10, 0]]),
            ],
        ),
        (
            LineString(
                [
                    [0, 0],
                    [5, 0],
                    [10, 0],
                ]
            ),
            [2.5, 7.5],
            [
                LineString([[0, 0], [2.5, 0]]),
                LineString([[2.5, 0], [5, 0], [7.5, 0]]),
                LineString([[7.5, 0], [10, 0]]),
            ],
        ),
        (
            LineString(
                [
                    [0, 0],
                    [10, 0],
                ]
            ),
            [],
            [
                LineString([[0, 0], [10, 0]]),
            ],
        ),
        (
            LineString(
                [
                    [0, 0],
                    [10, 0],
                ]
            ),
            [0, 10],
            [
                LineString([[0, 0], [10, 0]]),
            ],
        ),
        (
            LineString(
                [
                    [0, 0],
                    [10, 0],
                ]
            ),
            [5, 5],
            [
                LineString([[0, 0], [5, 0]]),
                LineString([[5, 0], [10, 0]]),
            ],
        ),
    ],
    ids=[
        "single split",
        "split at existing vertex",
        "multiple splits",
        "multiple segments",
        "no splits",
        "ignore endpoints",
        "duplicate distances",
    ],
)
def test_split_line_at_distances(
    line: LineString,
    distances: list[float],
    expected_geometries: list[LineString],
):
    result = split_line_at_distances(
        line,
        distances,
    )

    assert len(result) == len(expected_geometries)

    for result_geom, expected_geom in zip(
        result,
        expected_geometries,
        strict=True,
    ):
        assert equals_exact(
            result_geom,
            expected_geom,
            tolerance=1e-9,
        )


@pytest.mark.parametrize(
    (
        "input_geom",
        "expected",
    ),
    [
        (
            Point(0, 0),
            [Point(0, 0)],
        ),
        (
            MultiPoint([Point(0, 0), Point(1, 1)]),
            [Point(0, 0), Point(1, 1)],
        ),
    ],
    ids=[
        "single",
        "multi",
    ],
)
def test_ensure_geoms(
    input_geom: BaseGeometry,
    expected: list[BaseGeometry],
):
    assert ensure_geoms(input_geom) == expected  # ty: ignore[no-matching-overload]


@pytest.mark.parametrize(
    (
        "input_geom",
        "area_threshold",
        "expected",
    ),
    [
        (
            Polygon(),
            0.0,
            Polygon(),
        ),
        (
            MultiPolygon(),
            0.0,
            MultiPolygon(),
        ),
        (
            box(0, 0, 1, 1),
            0.0,
            box(0, 0, 1, 1),
        ),
        (
            MultiPolygon(
                [
                    box(0, 0, 1, 1),
                    box(5, 5, 6, 6),
                ]
            ),
            0.0,
            MultiPolygon(
                [
                    box(0, 0, 1, 1),
                    box(5, 5, 6, 6),
                ]
            ),
        ),
        (
            Polygon(
                shell=box(0, 0, 10, 10),
                holes=[
                    box(1, 1, 2, 2).exterior,
                    box(4, 4, 5, 5).exterior,
                ],
            ),
            0.0,
            Polygon(shell=box(0, 0, 10, 10)),
        ),
        (
            Polygon(
                shell=box(0, 0, 10, 10),
                holes=[
                    box(1, 1, 2, 2).exterior,
                    box(4, 4, 5, 5).exterior,
                    box(6, 6, 8, 8).exterior,
                ],
            ),
            1.0,
            Polygon(
                shell=box(0, 0, 10, 10),
                holes=[
                    box(6, 6, 8, 8).exterior,
                ],
            ),
        ),
        (
            MultiPolygon(
                [
                    Polygon(
                        shell=box(0, 0, 10, 10),
                        holes=[
                            box(1, 1, 2, 2).exterior,
                            box(4, 4, 5, 5).exterior,
                        ],
                    ),
                    Polygon(
                        shell=box(20, 20, 30, 30),
                        holes=[
                            box(21, 21, 22, 22).exterior,
                            box(24, 24, 25, 25).exterior,
                        ],
                    ),
                ]
            ),
            0.0,
            MultiPolygon(
                [
                    box(0, 0, 10, 10),
                    box(20, 20, 30, 30),
                ]
            ),
        ),
        (
            MultiPolygon(
                [
                    Polygon(
                        shell=box(0, 0, 10, 10),
                        holes=[
                            box(1, 1, 2, 2).exterior,
                            box(4, 4, 5, 5).exterior,
                            box(6, 6, 8, 8).exterior,
                        ],
                    ),
                    Polygon(
                        shell=box(20, 20, 30, 30),
                        holes=[
                            box(21, 21, 22, 22).exterior,
                            box(24, 24, 25, 25).exterior,
                            box(26, 26, 28, 28).exterior,
                        ],
                    ),
                ]
            ),
            1.0,
            MultiPolygon(
                [
                    Polygon(
                        shell=box(0, 0, 10, 10),
                        holes=[
                            box(6, 6, 8, 8).exterior,
                        ],
                    ),
                    Polygon(
                        shell=box(20, 20, 30, 30),
                        holes=[
                            box(26, 26, 28, 28).exterior,
                        ],
                    ),
                ]
            ),
        ),
    ],
    ids=[
        "empty_single_polygon",
        "empty_multi_polygon",
        "no_holes_single_polygon",
        "no_holes_multi_polygon",
        "remove_all_holes_single",
        "remove_some_holes_single",
        "remove_all_holes_multi",
        "remove_some_holes_multi",
    ],
)
def test_remove_holes(
    input_geom: Polygon | MultiPolygon,
    area_threshold: float,
    expected: Polygon | MultiPolygon,
):
    assert remove_holes(input_geom, area_threshold=area_threshold) == expected


@pytest.mark.parametrize(
    (
        "a",
        "b",
        "expected",
    ),
    [
        (10, 20, 10),
        (20, 10, 10),
        (45, 135, 90),
        (359, 1, 2),
        (1, 359, 2),
        (-10, 10, 20),
        (-170, 170, 20),
        (720, 90, 90),
    ],
    ids=[
        "simple",
        "simple_reversed",
        "right_angle",
        "wraparound_forward",
        "wraparound_reversed",
        "negative_angle",
        "negative_wraparound",
        "multiple_full_turns",
    ],
)
def test_angle_difference(
    a: float,
    b: float,
    expected: float,
):
    assert angle_difference(a, b) == expected


@pytest.mark.parametrize(
    (
        "a",
        "b",
    ),
    [
        (0, 1),
        (10, 350),
        (-45, 90),
        (123.4, -567.8),
    ],
    ids=[
        "small_difference",
        "wraparound",
        "negative_angle",
        "floating_point",
    ],
)
def test_angle_difference_is_symmetric(
    a: float,
    b: float,
):
    assert angle_difference(a, b) == angle_difference(b, a)


@pytest.mark.parametrize(
    (
        "input_geom",
        "unit",
        "expected",
    ),
    [
        (
            LineString([(0, 0), (1, 0)]),
            "degrees",
            0.0,
        ),
        (
            LineString([(0, 0), (1, 0), (1, 1)]),
            "degrees",
            45.0,
        ),
        (
            MultiLineString(
                [
                    [(0, 0), (1, 0)],
                    [(1, 0), (1, 1)],
                ]
            ),
            "degrees",
            45.0,
        ),
        (
            LineString([(0, 0), (1, 0)]),
            "radians",
            0.0,
        ),
        (
            LineString([(0, 0), (1, 0), (1, 1)]),
            "radians",
            np.pi / 4,
        ),
        (
            MultiLineString(
                [
                    [(0, 0), (1, 0)],
                    [(1, 0), (1, 1)],
                ]
            ),
            "radians",
            np.pi / 4,
        ),
    ],
    ids=[
        "linestring_degrees_horizontal",
        "linestring_degrees_mean",
        "multilinestring_degrees",
        "linestring_radians_horizontal",
        "linestring_radians_mean",
        "multilinestring_radians",
    ],
)
def test_line_mean_direction(
    input_geom: LineString | MultiLineString,
    unit: Literal["degrees", "radians"],
    expected: float,
):
    assert np.isclose(line_mean_direction(input_geom, unit=unit), expected)


@pytest.mark.parametrize(
    (
        "segment",
        "unit",
        "expected",
    ),
    [
        (LineString([(0, 0), (1, 0)]), "degrees", 0),
        (LineString([(0, 0), (0, 1)]), "degrees", 90),
        (LineString([(0, 0), (-1, 0)]), "degrees", 0),
        (LineString([(0, 0), (0, -1)]), "degrees", 90),
        (LineString([(0, 0), (1, 1)]), "degrees", 45),
        (LineString([(0, 0), (-1, 1)]), "degrees", 135),
        (LineString([(0, 0), (-1, -1)]), "degrees", 45),
        (LineString([(1, 0), (0, 0)]), "degrees", 0),
        (LineString([(1, 1), (0, 0)]), "degrees", 45),
        (LineString([(-1, 1), (0, 0)]), "degrees", 135),
        (LineString([(0, 0), (1, 0)]), "radians", 0),
        (LineString([(0, 0), (0, 1)]), "radians", np.pi / 2),
        (LineString([(0, 0), (1, 1)]), "radians", np.pi / 4),
        (LineString([(0, 0), (-1, 1)]), "radians", 3 * np.pi / 4),
    ],
    ids=[
        "east",
        "north",
        "west_normalized",
        "south_normalized",
        "northeast",
        "northwest",
        "southwest_normalized",
        "east_reversed",
        "northeast_reversed",
        "northwest_reversed",
        "radians_east",
        "radians_north",
        "radians_northeast",
        "radians_northwest",
    ],
)
def test_segment_direction(
    segment: LineString,
    unit: Literal["degrees", "radians"],
    expected: float,
):
    assert np.isclose(segment_direction(segment, unit=unit), expected)


@pytest.mark.parametrize(
    (
        "segment",
        "message",
    ),
    [
        (
            LineString(),
            "Input geometry must have two vertices.",
        ),
        (
            LineString([(0, 0), (1, 0), (2, 0)]),
            "Input geometry must have two vertices.",
        ),
        (
            LineString([(1, 1), (1, 1)]),
            "Segment has duplicate vertices.",
        ),
    ],
    ids=[
        "empty",
        "three_vertices",
        "duplicate_vertices",
    ],
)
def test_segment_direction_invalid_geometry(
    segment: LineString,
    message: str,
):
    with pytest.raises(GeometryOperationError, match=message):
        segment_direction(segment)


@pytest.mark.parametrize(
    (
        "line",
        "connection",
        "connection_at_end",
        "expected",
    ),
    [
        (
            LineString([[0, 0], [1, 0], [2, 0]]),
            Point(2, 0),
            True,
            LineString([[0, 0], [1, 0], [2, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0], [2, 0]]),
            Point(0, 0),
            True,
            LineString([[2, 0], [1, 0], [0, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0], [2, 0]]),
            Point(0, 0),
            False,
            LineString([[0, 0], [1, 0], [2, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0], [2, 0]]),
            Point(2, 0),
            False,
            LineString([[2, 0], [1, 0], [0, 0]]),
        ),
    ],
    ids=[
        "connection_at_end_already_oriented",
        "connection_at_end_reverse",
        "connection_at_start_already_oriented",
        "connection_at_start_reverse",
    ],
)
def test_orient_line_toward_point(
    line: LineString,
    connection: Point,
    connection_at_end: bool,
    expected: LineString,
):
    assert orient_line_toward_point(
        line,
        connection,
        connection_at_end=connection_at_end,
    ).equals(expected)


@pytest.mark.parametrize(
    (
        "line",
        "connection",
        "connection_at_end",
    ),
    [
        (
            LineString([[0, 0], [1, 0], [2, 0]]),
            Point(1, 0),
            True,
        ),
        (
            LineString([[0, 0], [1, 0], [2, 0]]),
            Point(1, 0),
            False,
        ),
    ],
    ids=[
        "connection_not_endpoint_at_end",
        "connection_not_endpoint_at_start",
    ],
)
def test_orient_line_toward_point_raises(
    line: LineString,
    connection: Point,
    connection_at_end: bool,
):
    with pytest.raises(
        GeometryOperationError,
        match=re.escape("Connection point is not an end point of the LineString."),
    ):
        orient_line_toward_point(
            line,
            connection,
            connection_at_end=connection_at_end,
        )


@pytest.mark.parametrize(
    (
        "a",
        "b",
        "expected",
    ),
    [
        (
            LineString([[0, 0], [1, 0]]),
            LineString([[1, 0], [2, 0]]),
            LineString([[0, 0], [1, 0], [2, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0], [2, 0]]),
            LineString([[2, 0], [3, 0], [4, 0]]),
            LineString([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0]]),
            LineString([[1, 0], [1, 1], [1, 2]]),
            LineString([[0, 0], [1, 0], [1, 1], [1, 2]]),
        ),
        (
            LineString([[0, 0], [1, 0], [2, 0]]),
            LineString([[2, 0], [2, 1]]),
            LineString([[0, 0], [1, 0], [2, 0], [2, 1]]),
        ),
        (
            LineString([[0, 0], [1, 0]]),
            LineString([[2, 0], [3, 0]]),
            LineString([[0, 0], [1, 0], [2, 0], [3, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0], [2, 0]]),
            LineString([[0, 0], [-1, 0]]),
            LineString([[0, 0], [1, 0], [2, 0], [0, 0], [-1, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0]]),
            LineString([[1, 0], [2, 0], [1, 0]]),
            LineString([[0, 0], [1, 0], [2, 0], [1, 0]]),
        ),
        (
            LineString([[0, 0], [1, 0], [2, 0]]),
            LineString([[2, 0], [1, 0], [0, 0]]),
            LineString([[0, 0], [1, 0], [2, 0], [1, 0], [0, 0]]),
        ),
    ],
    ids=[
        "simple_connection",
        "multiple_points",
        "right_angle",
        "vertical_connection",
        "no_shared_endpoint",
        "shared_start_point",
        "repeated_point",
        "overlapping_reverse",
    ],
)
def test_concat_lines(
    a: LineString,
    b: LineString,
    expected: LineString,
):
    assert concatenate_lines(a, b) == expected


@pytest.mark.parametrize(
    (
        "line_1",
        "line_2",
        "connection",
        "distance",
        "spline_subdivisions",
        "expected_1",
        "expected_2",
    ),
    [
        # Already correctly oriented.
        (
            LineString([[0, 0], [5, 0]]),
            LineString([[5, 0], [5, 5]]),
            Point(5, 0),
            2,
            5,
            LineString(
                [
                    [0, 0],
                    [3.0, 0.0],
                    [3.329, -0.032],
                    [3.780, -0.096],
                    [4.267, -0.144],
                    [4.7024, -0.128],
                    [5.0, 0.0],
                ]
            ),
            LineString(
                [
                    [5, 0],
                    [5.111, 0.282],
                    [5.095, 0.688],
                    [5.023, 1.153],
                    [4.967, 1.611],
                    [5, 2],
                    [5, 5],
                ]
            ),
        ),
        # Both lines need to be reversed.
        (
            LineString([[5, 0], [0, 0]]),
            LineString([[5, 5], [5, 0]]),
            Point(5, 0),
            2,
            5,
            LineString(
                [
                    [0, 0],
                    [3, 0],
                    [3.329, -0.032],
                    [3.780, -0.096],
                    [4.267, -0.144],
                    [4.702, -0.128],
                    [5, 0],
                ]
            ),
            LineString(
                [
                    [5, 0],
                    [5.111, 0.282],
                    [5.095, 0.688],
                    [5.023, 1.153],
                    [4.967, 1.611],
                    [5, 2],
                    [5, 5],
                ]
            ),
        ),
        # No shared boundary.
        (
            LineString([[0, 0], [5, 0]]),
            LineString([[10, 0], [10, 5]]),
            Point(5, 0),
            2,
            5,
            LineString([[0, 0], [5, 0]]),
            LineString([[10, 0], [10, 5]]),
        ),
        # Connection point is not the shared boundary point.
        (
            LineString([[0, 0], [5, 0]]),
            LineString([[5, 0], [5, 5]]),
            Point(0, 0),
            2,
            5,
            LineString([[0, 0], [5, 0]]),
            LineString([[5, 0], [5, 5]]),
        ),
        # Empty first line.
        (
            LineString(),
            LineString([[0, 0], [5, 0]]),
            Point(0, 0),
            2,
            5,
            LineString(),
            LineString([[0, 0], [5, 0]]),
        ),
        # Empty second line.
        (
            LineString([[0, 0], [5, 0]]),
            LineString(),
            Point(5, 0),
            2,
            5,
            LineString([[0, 0], [5, 0]]),
            LineString(),
        ),
        # Second line is too short.
        (
            LineString([[0, 0], [5, 0]]),
            LineString([[5, 0], [5.01, 0]]),
            Point(5, 0),
            2,
            5,
            LineString([[0, 0], [5, 0]]),
            LineString([[5, 0], [5.01, 0]]),
        ),
    ],
    ids=[
        "already_oriented",
        "both_reversed",
        "no_shared_boundary",
        "connection_not_shared_boundary",
        "empty_first_line",
        "empty_second_line",
        "second_line_too_short",
    ],
)
def test_smooth_around_connection_point_of_two_lines(
    line_1: LineString,
    line_2: LineString,
    connection: Point,
    distance: float,
    spline_subdivisions: int,
    expected_1: LineString,
    expected_2: LineString,
):
    result_1, result_2 = smooth_around_connection_point_of_two_lines(
        line_1,
        line_2,
        connection,
        distance,
        spline_subdivisions=spline_subdivisions,
    )

    assert result_1.equals_exact(expected_1, tolerance=0.2)
    assert result_2.equals_exact(expected_2, tolerance=0.2)


@pytest.mark.parametrize(
    ("input_geometry", "expected_geometry", "expects_warning"),
    [
        (
            box(0, 0, 10, 10),
            box(0, 0, 10, 10),
            False,
        ),
        (
            Polygon(  # bowtie
                [
                    (0, 0),
                    (4, 2),
                    (0, 2),
                    (2, 0),
                    (0, 0),
                ]
            ),
            Polygon(
                [
                    (4, 2),
                    (1.333, 0.66),
                    (0, 2),
                    (4, 2),
                ]
            ),
            False,
        ),
        (
            Polygon(  # donut
                [
                    (0, 0),
                    (10, 0),
                    (10, 10),
                    (0, 10),
                    (0, 0),
                    (3, 3),
                    (7, 3),
                    (7, 7),
                    (3, 7),
                    (3, 3),
                    (0, 0),
                ]
            ),
            Polygon(
                [
                    [0, 10],
                    [10, 10],
                    [10, 0],
                    [0, 0],
                    [0, 10],
                ],
                holes=[
                    [
                        [7, 3],
                        [7, 7],
                        [3, 7],
                        [3, 3],
                        [7, 3],
                    ]
                ],
            ),
            False,
        ),
        (
            Polygon(  # line collapse
                [
                    (0, 0),
                    (1, 0),
                    (2, 0),
                    (1, 0),
                    (0, 0),
                ]
            ),
            Polygon(
                [
                    (0, 0),
                    (1, 0),
                    (2, 0),
                    (1, 0),
                    (0, 0),
                ]
            ),
            True,
        ),
        (
            Polygon(  # spike
                [
                    (0, 0),
                    (4, 0),
                    (4, 4),
                    (2, 4),
                    (2, 2),
                    (2, 4),
                    (0, 4),
                    (0, 0),
                ]
            ),
            Polygon(
                [
                    [4, 4],
                    [4, 0],
                    [0, 0],
                    [0, 4],
                    [2, 4],
                    [4, 4],
                ]
            ),
            False,
        ),
        (
            Polygon(  # geometry collection
                [
                    (0, 0),
                    (2, 0),
                    (2, 2),
                    (0, 2),
                    (0, 0),
                    (3, 3),
                    (0, 0),
                ]
            ),
            Polygon(
                [
                    [0, 0],
                    [0, 2],
                    [2, 2],
                    [2, 0],
                    [0, 0],
                ],
            ),
            False,
        ),
    ],
    ids=[
        "valid_polygon",
        "bowtie",
        "donut",
        "line_collapse",
        "spike",
        "geometry_collection",
    ],
)
def test_make_valid_ensure_polygon(
    input_geometry: Polygon,
    expected_geometry: Polygon,
    expects_warning: bool,
):
    if expects_warning:
        with pytest.warns(UserWarning, match="Returning original geometry"):
            result = make_valid_ensure_polygon(input_geometry)
    else:
        with catch_warnings(category=UserWarning, action="ignore"):
            result = make_valid_ensure_polygon(input_geometry)

    assert result.equals_exact(expected_geometry, tolerance=0.3)


@pytest.mark.parametrize(
    ("input_geometry", "expected", "expects_warning"),
    [
        (
            box(0, 0, 10, 10),
            box(0, 0, 10, 10),
            False,
        ),
        (
            Polygon(  # bowtie
                [
                    (0, 0),
                    (4, 2),
                    (0, 2),
                    (2, 0),
                    (0, 0),
                ]
            ),
            MultiPolygon(
                [
                    Polygon([(2, 0), (0, 0), (1.333, 0.666), (2, 0)]),
                    Polygon([(4, 2), (1.333, 0.666), (0, 2), (4, 2)]),
                ]
            ),
            False,
        ),
        (
            Polygon(  # line collapse
                [
                    (0, 0),
                    (1, 0),
                    (2, 0),
                    (1, 0),
                    (0, 0),
                ]
            ),
            Polygon(
                [
                    (0, 0),
                    (1, 0),
                    (2, 0),
                    (1, 0),
                    (0, 0),
                ]
            ),
            True,
        ),
        (
            Polygon(  # spike
                [
                    (0, 0),
                    (4, 0),
                    (4, 4),
                    (2, 4),
                    (2, 6),
                    (2, 4),
                    (0, 4),
                    (0, 0),
                ]
            ),
            Polygon(
                [
                    [4, 4],
                    [4, 0],
                    [0, 0],
                    [0, 4],
                    [2, 4],
                    [4, 4],
                ]
            ),
            False,
        ),
        (
            Polygon(  # geometry collection
                [
                    (0, 0),
                    (2, 0),
                    (2, 2),
                    (0, 2),
                    (0, 0),
                    (3, 3),
                    (0, 0),
                ]
            ),
            Polygon(
                [
                    [0, 0],
                    [0, 2],
                    [2, 2],
                    [2, 0],
                    [0, 0],
                ],
            ),
            False,
        ),
    ],
    ids=[
        "unchanged",
        "bowtie",
        "line_collapse",
        "spike",
        "geometry_collection",
    ],
)
def test_make_valid_extract_polygons(
    input_geometry: Polygon,
    expected: Polygon | MultiPolygon,
    expects_warning: bool,
):
    if expects_warning:
        with pytest.warns(UserWarning, match="Returning original geometry"):
            result = make_valid_extract_polygons(input_geometry)
    else:
        with catch_warnings(category=UserWarning, action="ignore"):
            result = make_valid_extract_polygons(input_geometry)

    assert result.equals_exact(expected, tolerance=1e-3)


def test_make_valid_extract_polygons_silence_warning():
    line_collapse = Polygon([(0, 0), (1, 0), (2, 0), (1, 0), (0, 0)])

    # Turn warning to error and ensure it's not raised
    with catch_warnings(category=UserWarning, action="error"):
        result = make_valid_extract_polygons(
            line_collapse,
            warn_if_unrepairable=False,
        )

    assert result.equals(line_collapse)


@pytest.mark.parametrize(
    ("input_geom", "expected"),
    [
        (
            LineString([(0, 0), (1, 1), (2, 0)]),
            LineString([(0, 0), (1, 1), (2, 0)]),
        ),
        (
            LineString(
                [
                    (0, 0),
                    (1, 0),
                    (1, 1),
                    (0.5, 1),
                    (0.5, -1),
                ]
            ),
            MultiLineString(
                [
                    LineString([(0, 0), (0.5, 0)]),
                    LineString([(0.5, 0), (1, 0), (1, 1), (0.5, 1), (0.5, 0)]),
                    LineString([(0.5, 0), (0.5, -1)]),
                ]
            ),
        ),
    ],
    ids=[
        "unchanged",
        "self_crossing",
    ],
)
def test_node_non_simple(
    input_geom: LineString,
    expected: LineString | MultiLineString,
):
    assert node_non_simple(input_geom) == expected


@pytest.mark.parametrize(
    ("input_geom", "expected", "expects_warning"),
    [
        (
            LineString([(0, 0), (1, 1), (2, 0)]),
            LineString([(0, 0), (1, 1), (2, 0)]),
            False,
        ),
        (
            LineString([(1, 1), (1, 1)]),
            LineString([(1, 1), (1, 1)]),
            True,
        ),
    ],
    ids=[
        "unchanged",
        "point_collapse",
    ],
)
def test_make_valid_extract_linestrings(
    input_geom: LineString,
    expected: LineString | MultiLineString,
    expects_warning: bool,
):
    if expects_warning:
        with pytest.warns(UserWarning, match="Returning original geometry"):
            result = make_valid_extract_linestrings(input_geom)
    else:
        with catch_warnings(category=UserWarning, action="ignore"):
            result = make_valid_extract_linestrings(input_geom)

    assert result == expected


@pytest.mark.parametrize(
    ("line", "vertex", "expected_segments"),
    [
        (
            LineString(),
            Point(),
            np.empty((0, 2, 2)),
        ),
        (
            LineString(),
            Point(0, 0),
            np.empty((0, 2, 2)),
        ),
        (
            LineString([[0, 0], [0, 0]]),
            Point(),
            np.empty((0, 2, 2)),
        ),
        (
            LineString([(0, 0), (1, 0)]),
            Point(0, 0),
            np.array([[[0.0, 0.0], [1.0, 0.0]]]),
        ),
        (
            LineString([(0, 0), (1, 0)]),
            Point(1, 0),
            np.array([[[1.0, 0.0], [0.0, 0.0]]]),
        ),
        (
            LineString([(0, 0), (1, 0), (1, 2)]),
            Point(1, 0),
            np.array(
                [
                    [[1.0, 0.0], [1.0, 2.0]],
                    [[1.0, 0.0], [0.0, 0.0]],
                ]
            ),
        ),
        (
            LineString([(0, 0), (1, 0), (1, 2), (2, 2)]),
            Point(1, 2),
            np.array(
                [
                    [[1.0, 2.0], [2.0, 2.0]],
                    [[1.0, 2.0], [1.0, 0.0]],
                ]
            ),
        ),
        (
            LineString([(0, 0), (1, 1)]),
            Point(10, 10),
            np.empty((0, 2, 2)),
        ),
        (
            LineString([(0, 0, 0), (0, 1, 5)]),
            Point(0, 0, 0),
            np.array([[[0.0, 0.0, 0.0], [0.0, 1.0, 5.0]]]),
        ),
    ],
    ids=[
        "both_empty",
        "empty_line",
        "empty_point",
        "start",
        "end",
        "interior_2_segments",
        "interior_3_segments",
        "tolerance",
        "3d",
    ],
)
def test_get_connected_segments(
    line: LineString | MultiLineString,
    vertex: Point,
    expected_segments: np.ndarray,
) -> None:
    np.testing.assert_allclose(get_connected_segments(line, vertex), expected_segments)


@pytest.mark.parametrize(
    ("line", "vertex"),
    [
        (
            LineString([(0, 0), (1, 1)]),
            Point(0, 0, 0),
        ),
        (
            LineString([(0, 0, 0), (1, 1, 1)]),
            Point(0, 0),
        ),
    ],
    ids=[
        "2d_line_3d_vertex",
        "3d_line_2d_vertex",
    ],
)
def test_get_connected_segments_raises(
    line: LineString | MultiLineString,
    vertex: Point,
) -> None:
    with pytest.raises(GeometryOperationError, match="Input dimensions must match!"):
        get_connected_segments(line, vertex)


@pytest.mark.parametrize(
    ("line", "vertex", "expected_vectors"),
    [
        (
            LineString(),
            Point(),
            np.empty((0, 2)),
        ),
        (
            LineString(),
            Point(0, 0),
            np.empty((0, 2)),
        ),
        (
            LineString([[0, 0], [0, 0]]),
            Point(),
            np.empty((0, 2)),
        ),
        (
            LineString([(0, 0), (1, 0)]),
            Point(0, 0),
            np.array([[1.0, 0.0]]),
        ),
        (
            LineString([(0, 0), (1, 0)]),
            Point(1, 0),
            np.array([[-1.0, 0.0]]),
        ),
        (
            LineString([(0, 0), (1, 0), (1, 2)]),
            Point(1, 0),
            np.array(
                [
                    [0.0, 1.0],
                    [-1.0, 0.0],
                ]
            ),
        ),
        (
            LineString([(0, 0), (1, 0), (1, 2), (2, 2)]),
            Point(1, 2),
            np.array(
                [
                    [1.0, 0.0],
                    [0.0, -1.0],
                ]
            ),
        ),
        (
            LineString([(0, 0), (1, 1)]),
            Point(10, 10),
            np.empty((0, 2)),
        ),
        (
            LineString([(0.5, 0.5, 0.5), (0, 1, 5)]),
            Point(0.5, 0.5, 0.5),
            np.array([[-0.707107, 0.707107, 6.36396]]),
        ),
    ],
    ids=[
        "both_empty",
        "empty_line",
        "empty_point",
        "start",
        "end",
        "interior_2_segments",
        "interior_3_segments",
        "tolerance",
        "3d",
    ],
)
def test_get_connected_unit_vectors(
    line: LineString | MultiLineString,
    vertex: Point,
    expected_vectors: np.ndarray,
) -> None:
    res = get_connected_unit_vectors(line, vertex)

    assert res.shape == expected_vectors.shape

    if expected_vectors.size > 0:
        np.testing.assert_allclose(res, expected_vectors, atol=1e-5)


@pytest.mark.parametrize(
    ("geom", "point", "length", "expected"),
    [
        (
            LineString(),
            Point(0, 0),
            1.0,
            LineString(),
        ),
        (
            LineString([(0, 0), (10, 0)]),
            Point(),
            1.0,
            LineString(),
        ),
        (
            LineString([(0, 0), (1, 0)]),
            Point(0, 0),
            1.0,
            LineString([(0.0, -0.5), (0.0, 0.0), (0.0, 0.5)]),
        ),
        (
            LineString([(-1, 0), (0, 0), (1, 0)]),
            Point(0, 0),
            2.0,
            LineString([(0.0, -1.0), (0.0, 0.0), (0.0, 1.0)]),
        ),
        (
            LineString([(-1, 0), (0, 0), (0, -1)]),
            Point(0, 0),
            1.0,
            LineString(
                [
                    (-0.3535, -0.3535),
                    (0.0, 0.0),
                    (0.3535, 0.3535),
                ]
            ),
        ),
        (
            MultiLineString(
                [
                    [(0, 0), (10, 0)],
                    [(0, 0), (0, 10)],
                    [(0, 0), (0, -10)],
                ]
            ),
            Point(0, 0),
            2.0,
            LineString(
                [
                    (-0.7071, -0.7071),
                    (0.0, 0.0),
                    (0.7071, 0.7071),
                ]
            ),
        ),
        (
            LineString([(0, 0, 5), (10, 0, 15)]),
            Point(0, 0, 5),
            2.0,
            LineString([(0.0, -1.0), (0.0, 0.0), (0.0, 1.0)]),
        ),
        (
            LineString([(10, 10), (20, 20)]),
            Point(0, 0),
            1.0,
            LineString(),
        ),
    ],
    ids=[
        "empty_line",
        "empty_point",
        "start_point",
        "interior_straight_line",
        "right_angle",
        "three_segments",
        "3d",
        "tolerance",
    ],
)
def test_create_crossing_line_at_vertex(
    geom: LineString | MultiLineString,
    point: Point,
    length: float,
    expected: LineString,
):
    assert create_crossing_line_at_vertex(geom, point, length=length).equals_exact(
        expected, tolerance=0.5
    )


@pytest.mark.parametrize(
    ("input_data", "precision", "expected"),
    [
        pytest.param(
            GeoDataFrame(geometry=[]),
            6,
            [],
            id="empty_gdf",
        ),
        pytest.param(
            GeoDataFrame(
                geometry=[LineString([(0, 0), (1, 1)])],
            ),
            6,
            [],
            id="single_line",
        ),
        pytest.param(
            GeoDataFrame(
                geometry=[LineString([(0, 0), (1, 1), (0, 0)])],
            ),
            6,
            [],
            id="closed_line",
        ),
        pytest.param(
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (1, 1)]),
                    LineString([(1, 1), (2, 2)]),
                ],
            ),
            6,
            [Point(1, 1)],
            id="two_connected",
        ),
        pytest.param(
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (1, 1)]),
                    LineString([(1, 1), (2, 2)]),
                    LineString([(1, 1), (3, 3)]),
                ],
            ),
            6,
            [Point(1, 1)],
            id="three_connected",
        ),
        pytest.param(
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0.0000001), (1, 1)]),
                    LineString([(0, 0.0000002), (2, 2)]),
                ],
            ),
            6,
            [Point(0, 0)],
            id="precision_matches",
        ),
        pytest.param(
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0.0000001), (1, 1)]),
                    LineString([(0, 0.0000002), (2, 2)]),
                ],
            ),
            None,
            [],
            id="precision_does_not_match",
        ),
    ],
)
def test_get_line_connection_points(
    input_data: GeoDataFrame,
    precision: int | None,
    expected: list[Point],
):
    result = get_line_connection_points(input_data, precision=precision)
    assert len(result) == len(expected)

    for i in range(len(result)):
        assert result[i].equals_exact(expected[i])


@pytest.mark.parametrize(
    ("geoms", "sigma", "expected"),
    [
        pytest.param(
            np.array([], dtype=object),
            1.0,
            np.array([], dtype=object),
            id="empty",
        ),
        pytest.param(
            np.array([LineString([[0, 0], [10, 0]])], dtype=object),
            1.0,
            np.array([LineString([[0, 0], [10, 0]])], dtype=object),
            id="straight_line",
        ),
        pytest.param(
            np.array(
                [LineString([[0, 0], [2.5, 5], [5, 10], [7.5, 5], [10, 0]])],
                dtype=object,
            ),
            10.0,
            np.array(
                [
                    LineString(
                        [
                            [0.0, 0.0],
                            [3.798, 2.404],
                            [5.0, 2.442],
                            [6.202, 2.404],
                            [10.0, 0.0],
                        ]
                    )
                ],
                dtype=object,
            ),
            id="smoothed",
        ),
        pytest.param(
            np.array(
                [LineString([[0, 0], [0, 10], [10, 10], [10, 0], [0, 0]])],
                dtype=object,
            ),
            10.0,
            np.array(
                [
                    LineString(
                        [
                            [4.491, 4.491],
                            [4.491, 5.509],
                            [5.509, 5.509],
                            [5.509, 4.491],
                            [4.491, 4.491],
                        ]
                    )
                ],
                dtype=object,
            ),
            id="closed_ring",
        ),
        pytest.param(
            np.array(
                [
                    LineString([[0, 0], [2.5, 5], [5, 10], [7.5, 5], [10, 0]]),
                    LineString([[0, 0], [0, 10], [10, 10], [10, 0], [0, 0]]),
                ],
                dtype=object,
            ),
            10.0,
            np.array(
                [
                    LineString(
                        [
                            [0.0, 0.0],
                            [3.798, 2.404],
                            [5.0, 2.442],
                            [6.202, 2.404],
                            [10.0, 0.0],
                        ]
                    ),
                    LineString(
                        [
                            [4.491, 4.491],
                            [4.491, 5.509],
                            [5.509, 5.509],
                            [5.509, 4.491],
                            [4.491, 4.491],
                        ]
                    ),
                ],
                dtype=object,
            ),
            id="multiple",
        ),
        pytest.param(
            np.array([LineString([[0, 0], [5, 2], [10, 0]])], dtype=object),
            0.001,
            np.array([LineString([[0, 0], [5, 2], [10, 0]])], dtype=object),
            id="small_sigma",
        ),
    ],
)
def test_gaussian_smooth(
    geoms: np.ndarray,
    sigma: float,
    expected: np.ndarray,
):
    result = gaussian_smooth(geoms, sigma)

    for result_geom, expected_geom in zip(result, expected, strict=True):
        assert equals_exact(result_geom, expected_geom, tolerance=1e-3)


@pytest.mark.parametrize(
    ("geoms", "expected_msg"),
    [
        pytest.param(
            np.array([Point(0, 0)], dtype=object),
            "All geometries must contain at least 2 vertexes.",
            id="insufficient_vertices_point",
        ),
        pytest.param(
            np.array([LineString([[0, 0], [0, 0]])], dtype=object),
            "Geometries with no length found.",
            id="zero_length_linestring",
        ),
    ],
)
def test_gaussian_smooth_raises(
    geoms: np.ndarray,
    expected_msg: str,
):
    with pytest.raises(GeometryOperationError, match=expected_msg):
        gaussian_smooth(geoms, 1.0)


@pytest.mark.parametrize(
    ("line", "start_distance", "end_distance", "expected"),
    [
        pytest.param(
            LineString([[0, 0], [10, 0]]),
            2.0,
            7.0,
            LineString([[2, 0], [7, 0]]),
            id="cut_middle",
        ),
        pytest.param(
            LineString([[0, 0], [10, 0]]),
            7.0,
            2.0,
            LineString([[2, 0], [7, 0]]),
            id="distance_wrong_order",
        ),
        pytest.param(
            LineString([[0, 0], [5, 0], [5, 10]]),
            2.0,
            8.0,
            LineString([[2, 0], [5, 0], [5, 3]]),
            id="vertex_in_middle",
        ),
        pytest.param(
            LineString([[0, 0], [10, 0]]),
            -5.0,
            15.0,
            LineString([[0, 0], [10, 0]]),
            id="clamp",
        ),
        pytest.param(
            LineString([[0, 0], [5, 0], [10, 0]]),
            5.0,
            10.0,
            LineString([[5, 0], [10, 0]]),
            id="starts_at_vertex",
        ),
        pytest.param(
            LineString([[0, 0, 0], [1, 0, 100], [2, 0, 0]]),
            0.5,
            1.5,
            LineString([[0.5, 0, 50], [1, 0, 100], [1.5, 0, 50]]),
            id="z",
        ),
    ],
)
def test_substring(
    line: LineString,
    start_distance: float,
    end_distance: float,
    expected: LineString,
):
    result = substring(line, start_distance, end_distance)
    assert equals_exact(result, expected)


@pytest.mark.parametrize(
    ("geom", "unit", "expected"),
    [
        pytest.param(
            LineString([[0, 0], [10, 0]]),
            "degrees",
            0.0,
            id="horizontal_degrees",
        ),
        pytest.param(
            LineString([[0, 0], [0, 10]]),
            "degrees",
            90.0,
            id="vertical_degrees",
        ),
        pytest.param(
            LineString([[0, 0], [0, 10]]),
            "radians",
            np.pi / 2,
            id="vertical_radians",
        ),
        pytest.param(
            LineString([[0, 0], [10, 10]]),
            "degrees",
            45.0,
            id="diagonal_45_degrees",
        ),
        pytest.param(
            LineString([[10, 0], [0, 0]]),
            "degrees",
            0.0,
            id="reversed_direction",
        ),
        pytest.param(
            LineString([[0, 0], [10, 0], [10, 10]]),
            "degrees",
            45.0,
            id="equal_length_perpendicular_segments",
        ),
        pytest.param(
            LineString([[0, 0], [0, 0]]),
            "degrees",
            0.0,
            id="zero_length_linestring",
        ),
        pytest.param(
            LineString([]),
            "degrees",
            0.0,
            id="empty_linestring",
        ),
    ],
)
def test_line_length_weighted_directions(
    geom: LineString,
    unit: Literal["degrees", "radians"],
    expected: float,
):
    result = line_length_weighted_directions(np.array([geom]), unit=unit)[0]
    assert np.isclose(result, expected)


@pytest.mark.parametrize(
    ("geoms", "expected"),
    [
        pytest.param(
            [],
            np.array([], dtype=np.float64),
            id="empty_input_array",
        ),
        pytest.param(
            [LineString([[0, 0], [10, 0]])],
            np.array([10.0]),
            id="single_segment_linestring",
        ),
        pytest.param(
            [LineString([[0, 0], [3, 0], [10, 0]])],
            np.array([5.0]),  # Total length 10 / 2 segments
            id="multi_segment_linestring",
        ),
        pytest.param(
            [
                LineString([[0, 0], [10, 0]]),
                LineString([[0, 0], [10, 0], [10, 10]]),
                LineString([[0, 0], [0, 0]]),
                LineString([]),
            ],
            np.array([10.0, 10.0, 0.0, 0.0]),
            id="mixed_geometries_including_empty_and_zero_length",
        ),
    ],
)
def test_mean_segment_lengths(
    geoms: np.ndarray,
    expected: np.ndarray,
):
    result = mean_segment_lengths(geoms)
    assert np.allclose(result, expected)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        pytest.param([0], [0], [0], id="same"),
        pytest.param([0], [10], [10], id="small_difference"),
        pytest.param([10], [0], [10], id="small_difference_reversed"),
        pytest.param([179], [1], [2], id="wraparound_forward"),
        pytest.param([1], [179], [2], id="wraparound_reversed"),
        pytest.param([45], [135], [90], id="big"),
        pytest.param(
            [0, 10, 179],
            [0, 20, 1],
            [0, 10, 2],
            id="multiple",
        ),
    ],
)
def test_circular_direction_difference(
    a: np.ndarray,
    b: np.ndarray,
    expected: np.ndarray,
):
    result = circular_direction_difference(np.array(a), np.array(b))
    np.testing.assert_allclose(result, np.array(expected))


@pytest.mark.parametrize(
    ("lines", "allowed_direction_difference", "expected_chain_ids", "expected_geoms"),
    [
        pytest.param(
            [LineString([(0, 0), (100, 0)])],
            10.0,
            [0],
            [LineString([(0, 0), (100, 0)])],
            id="single_line",
        ),
        pytest.param(
            [
                LineString([(0, 0), (50, 0)]),
                LineString([(50, 0), (100, 0)]),
            ],
            10.0,
            [0, 0],
            [LineString([(0, 0), (100, 0)])],
            id="collinear_touching_chained",
        ),
        pytest.param(
            [
                LineString([(0, 0), (40, 0)]),
                LineString([(60, 0), (100, 0)]),
            ],
            10.0,
            [0, 1],
            [
                LineString([(0, 0), (40, 0)]),
                LineString([(60, 0), (100, 0)]),
            ],
            id="collinear_disjoint_not_chained",
        ),
        pytest.param(
            [
                LineString([(0, 0), (50, 0)]),
                LineString([(50, 0), (50, 50)]),
            ],
            10.0,
            [0, 1],
            [
                LineString([(0, 0), (50, 0)]),
                LineString([(50, 0), (50, 50)]),
            ],
            id="perpendicular_touching_not_chained",
        ),
        pytest.param(
            [
                LineString([(0, 50), (50, 50)]),
                LineString([(50, 50), (100, 50)]),
                LineString([(50, 0), (50, 50)]),
                LineString([(50, 50), (50, 100)]),
            ],
            10.0,
            [0, 0, 1, 1],
            [
                LineString([(0, 50), (100, 50)]),
                LineString([(50, 0), (50, 100)]),
            ],
            id="grid_junction_splits_by_orientation",
        ),
        pytest.param(
            [
                LineString([(0, 0), (100, 0)]),
                LineString([(100, 0), (200, 100 * np.tan(np.radians(5)))]),
            ],
            10.0,
            [0, 0],
            [LineString([(0, 0), (100, 0), (200, 100 * np.tan(np.radians(5)))])],
            id="bend_within_tolerance_chained",
        ),
        pytest.param(
            [
                LineString([(0, 0), (100, 0)]),
                LineString([(100, 0), (200, 100 * np.tan(np.radians(15)))]),
            ],
            10.0,
            [0, 1],
            [
                LineString([(0, 0), (100, 0)]),
                LineString([(100, 0), (200, 100 * np.tan(np.radians(15)))]),
            ],
            id="bend_outside_tolerance_not_chained",
        ),
        pytest.param(
            [
                LineString([(0, 0), (100, -1.75)]),
                LineString([(100, -1.75), (200, 0)]),
            ],
            10.0,
            [0, 0],
            [LineString([(0, 0), (100, -1.75), (200, 0)])],
            id="orientation_wraps_around_180",
        ),
        pytest.param(
            [
                LineString([(0, 0), (100, 0)]),
                LineString([(0, 0), (100, 10)]),
                LineString([(0, 0), (100, 20)]),
            ],
            10.0,
            [0, 0, 0],
            [
                MultiLineString(
                    [
                        [(0, 0), (100, 0)],
                        [(0, 0), (100, 10)],
                        [(0, 0), (100, 20)],
                    ]
                )
            ],
            id="fan_chained_transitively",
        ),
        pytest.param(
            [
                LineString([(0, 0), (50, 0)]),
                LineString([(0, 10), (100, 10)]),
                LineString([(50, 0), (100, 0)]),
            ],
            10.0,
            [0, 1, 0],
            [
                LineString([(0, 0), (100, 0)]),
                LineString([(0, 10), (100, 10)]),
            ],
            id="non_adjacent_input_order",
        ),
        pytest.param(
            [
                LineString([(0, 0), (100, 0)]),
                LineString([(0, -2), (100, 2)]),
            ],
            10.0,
            [0, 0],
            [
                MultiLineString(
                    [
                        [(0, 0), (100, 0)],
                        [(0, -2), (100, 2)],
                    ]
                )
            ],
            id="shallow_crossing_chained",
        ),
        pytest.param(
            [
                LineString([(0, 0), (100, 0)]),
                LineString([(50, -50), (50, 50)]),
            ],
            10.0,
            [0, 1],
            [
                LineString([(0, 0), (100, 0)]),
                LineString([(50, -50), (50, 50)]),
            ],
            id="steep_crossing_not_chained",
        ),
    ],
)
def test_build_collinear_chains(
    lines: list[LineString],
    allowed_direction_difference: float,
    expected_chain_ids: list[int],
    expected_geoms: list[LineString],
):
    geoms = np.array(lines, dtype=object)
    directions = line_length_weighted_directions(geoms)

    chain_ids, chain_geoms = build_collinear_chains(
        geoms,
        directions,
        allowed_direction_difference,
    )

    np.testing.assert_array_equal(chain_ids, expected_chain_ids)
    assert len(chain_geoms) == len(expected_geoms)

    for actual, expected in zip(chain_geoms, expected_geoms, strict=True):
        assert actual.geom_type == expected.geom_type
        assert equals(actual, expected)


@pytest.mark.parametrize(
    (
        "geoms",
        "precision",
        "expected_components",
        "expected_node_degrees",
    ),
    [
        pytest.param(
            [],
            None,
            [],
            [],
            id="empty",
        ),
        pytest.param(
            [LineString([(0, 0), (1, 0)])],
            None,
            [2],
            [1, 1],
            id="single_line",
        ),
        pytest.param(
            [
                LineString([(0, 0), (1, 0)]),
                LineString([(1, 0), (2, 0)]),
                LineString([(2, 0), (3, 0)]),
            ],
            None,
            [1, 1, 1],
            [1, 2, 2, 1],
            id="chain",
        ),
        pytest.param(
            [
                LineString([(0, 0), (1, 0)]),
                LineString([(2, 0), (1, 0)]),
            ],
            None,
            [1, 1],
            [1, 2, 1],
            id="reversed_line",
        ),
        pytest.param(
            [
                LineString([(0, 0), (1, 0)]),
                LineString([(10, 0), (11, 0)]),
            ],
            None,
            [4, 5],
            [1, 1, 1, 1],
            id="disconnected_lines",
        ),
        pytest.param(
            [
                LineString([(-2, 0), (-1, 0)]),
                LineString([(-1, 0), (0, 0)]),
                LineString([(0, 0), (1, 0)]),
                LineString([(0, 0), (0, 1)]),
            ],
            None,
            [1, 1, 5, 6],
            [1, 2, 3, 1, 1],
            id="chain_stops_at_junction",
        ),
        pytest.param(
            [
                LineString([(0, 0), (1, 0)]),
                LineString([(1, 0), (0, 1)]),
                LineString([(0, 1), (0, 0)]),
            ],
            None,
            [0, 0, 0],
            [2, 2, 2],
            id="cycle",
        ),
        pytest.param(
            [LineString([(0, 0), (1, 0), (0, 1), (0, 0)])],
            None,
            [0],
            [2],
            id="closed_line",
        ),
        pytest.param(
            [
                LineString([(-1, 0), (1, 0)]),
                LineString([(0, -1), (0, 1)]),
            ],
            None,
            [4, 5],
            [1, 1, 1, 1],
            id="interior_crossing_is_not_connected",
        ),
        pytest.param(
            [
                LineString([(0, 0), (2, 0)]),
                LineString([(1, 0), (1, 1)]),
            ],
            None,
            [4, 5],
            [1, 1, 1, 1],
            id="endpoint_on_interior_is_not_connected",
        ),
        pytest.param(
            [
                LineString([(0, 0), (1, 0)]),
                LineString([(1.0000004, 0), (2, 0)]),
            ],
            6,
            [1, 1],
            [1, 2, 1],
            id="rounded_endpoints_connect",
        ),
        pytest.param(
            [
                LineString([(0, 0), (1, 0)]),
                LineString([(1.0000004, 0), (2, 0)]),
            ],
            None,
            [4, 5],
            [1, 1, 1, 1],
            id="exact_endpoints_remain_disconnected",
        ),
    ],
)
def test_get_contiguous_line_components(
    geoms: list[LineString],
    precision: int | None,
    expected_components: list[int],
    expected_node_degrees: list[int],
):
    for _g in geoms:
        pass
    component_ids, node_degrees = get_contiguous_line_components(
        np.array(geoms, dtype=object),
        precision=precision,
    )

    np.testing.assert_array_equal(component_ids, expected_components)
    np.testing.assert_array_equal(node_degrees, expected_node_degrees)


@pytest.mark.parametrize(
    ("geoms", "tolerance", "skip_coords", "expected"),
    [
        (
            GeoSeries(
                [Polygon([(0, 0), (5, 0.1), (10, 0), (10, 10), (0, 10)])],
            ),
            1.0,
            None,
            GeoSeries(
                [Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])],
            ),
        ),
        (
            GeoSeries(
                [Polygon([(0, 0), (5, 0.1), (10, 0), (10, 10), (0, 10)])],
            ),
            1.0,
            {(5.0, 0.1)},
            GeoSeries(
                [Polygon([(0, 0), (5, 0.1), (10, 0), (10, 10), (0, 10)])],
            ),
        ),
        (
            GeoSeries(
                [Polygon([(0, 0), (5, 0.1), (10, 0), (10, 10), (0, 10)])],
            ),
            1.0,
            MultiPoint([(5, 0.1)]),
            GeoSeries(
                [Polygon([(0, 0), (5, 0.1), (10, 0), (10, 10), (0, 10)])],
            ),
        ),
        (
            GeoSeries(
                [Polygon([(0, 0), (5, 0.1), (10, 0), (10, 10), (0, 10)])],
            ),
            1.0,
            {(7.0, 7.0)},
            GeoSeries(
                [Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])],
            ),
        ),
        (
            GeoSeries(
                [
                    Polygon(
                        [(0, 0), (10, 0), (10, 10), (0, 10)],
                        holes=[[(4, 4), (5, 4.1), (6, 4), (6, 6), (4, 6)]],
                    )
                ]
            ),
            1.0,
            None,
            GeoSeries(
                [
                    Polygon(
                        [(0, 0), (10, 0), (10, 10), (0, 10)],
                        holes=[[(4, 4), (6, 4), (6, 6), (4, 6)]],
                    )
                ]
            ),
        ),
        (
            GeoSeries([Polygon([(0, 0), (1, 0), (0, 1)])]),
            100.0,
            None,
            GeoSeries([Polygon([(0, 0), (1, 0), (0, 1)])]),
        ),
        (
            GeoSeries(
                [
                    Polygon([(0, 0), (5, 0.1), (10, 0), (10, 10), (0, 10)]),
                    Polygon([(20, 0), (25, 0.1), (30, 0), (30, 10), (20, 10)]),
                ],
                index=["a", "b"],
            ),
            1.0,
            None,
            GeoSeries(
                [
                    Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
                    Polygon([(20, 0), (30, 0), (30, 10), (20, 10)]),
                ],
                index=["a", "b"],
            ),
        ),
        (
            GeoSeries([], dtype="geometry"),
            1.0,
            None,
            GeoSeries([], dtype="geometry"),
        ),
    ],
    ids=[
        "removes_vertex",
        "keeps_skip_coord_from_set",
        "keeps_skip_coord_from_multipoint",
        "unused_skip_coord",
        "simplifies_interior_ring",
        "keeps_ring_which_would_collapse",
        "multiple_geoms_keep_index",
        "empty",
    ],
)
def test_visvalingam_whyatt_simplify_conditional(
    geoms: GeoSeries,
    tolerance: float,
    skip_coords: set[tuple[float, float]] | MultiPoint | None,
    expected: GeoSeries,
):
    assert_geoseries_equal(
        visvalingam_whyatt_simplify_conditional(
            geoms,
            tolerance,
            skip_coords=skip_coords,
        ),
        expected,
    )


@pytest.mark.parametrize(
    ("geoms", "others", "predicate", "expected", "exclusive"),
    [
        pytest.param(
            [box(0, 0, 10, 10)],
            [box(1, 1, 2, 2), box(2, 1, 3, 2)],
            "contains",
            [box(1, 1, 3, 2)],
            False,
            id="unions_multiple_matches",
        ),
        pytest.param(
            [box(0, 0, 10, 10), box(20, 20, 30, 30)],
            [box(1, 1, 2, 2)],
            "contains",
            [box(1, 1, 2, 2), GeometryCollection()],
            False,
            id="no_match_gives_empty",
        ),
        pytest.param(
            [box(0, 0, 10, 10), box(20, 20, 30, 30)],
            [box(21, 21, 22, 22), box(1, 1, 2, 2)],
            "contains",
            [box(1, 1, 2, 2), box(21, 21, 22, 22)],
            False,
            id="keeps_geoms_order",
        ),
        pytest.param(
            [box(0, 0, 10, 10)],
            [box(5, 5, 15, 15)],
            "contains",
            [GeometryCollection()],
            False,
            id="predicate_is_respected",
        ),
        pytest.param(
            [box(0, 0, 10, 10)],
            [box(5, 5, 15, 15)],
            "intersects",
            [box(5, 5, 15, 15)],
            False,
            id="intersects",
        ),
        pytest.param(
            [box(0, 0, 10, 10)],
            [],
            "contains",
            [GeometryCollection()],
            False,
            id="empty_others",
        ),
        pytest.param(
            [],
            [box(0, 0, 1, 1)],
            "contains",
            [],
            False,
            id="empty_geoms",
        ),
        pytest.param(
            [box(0, 0, 10, 10), box(10, 0, 20, 10)],
            [box(9, 1, 11, 2), box(1, 4, 2, 5)],
            "intersects",
            [box(1, 4, 2, 5), GeometryCollection()],
            True,
            id="exclusive",
        ),
    ],
)
def test_union_by_predicate(
    geoms: list[BaseGeometry],
    others: list[BaseGeometry],
    predicate: Literal["contains", "intersects"],
    expected: list[BaseGeometry],
    exclusive: bool,
):
    result = union_by_predicate(
        GeoSeries(geoms),
        GeoSeries(others),
        predicate,
        exclusive=exclusive,
    )

    assert len(result) == len(expected)
    for actual_geom, expected_geom in zip(result, expected, strict=True):
        assert actual_geom.equals(expected_geom)


@pytest.mark.parametrize(
    ("geoms", "expected"),
    [
        pytest.param([], [], id="empty"),
        pytest.param([box(0, 0, 1, 1)], [], id="no_ring"),
        pytest.param(
            [Polygon(box(0, 0, 10, 10).exterior, [box(2, 2, 4, 4).exterior])],
            [Polygon([(4, 2), (2, 2), (2, 4), (4, 4)])],
            id="one_ring",
        ),
        pytest.param(
            [
                Polygon([(0, 0), (10, 0), (10, 4), (0, 4)]),
                Polygon([(0, 4), (10, 4), (10, 10), (0, 10)]),
            ],
            [],
            id="touching_polygons_no_gap",
        ),
        pytest.param(
            [
                box(0, 0, 10, 2),
                box(0, 8, 10, 10),
                box(0, 2, 2, 8),
                box(8, 2, 10, 8),
            ],
            [Polygon([(8, 2), (2, 2), (2, 8), (8, 8)])],
            id="touching_polygons_have_gap",
        ),
        pytest.param(
            [box(0, 0, 1, 1), box(5, 5, 6, 6)],
            [],
            id="separate_polygons_no_gap",
        ),
    ],
)
def test_extract_interior_rings_of_union(
    geoms: list[Polygon],
    expected: list[Polygon],
):
    result = extract_interior_rings_of_union(GeoSeries(geoms, dtype="geometry"))

    assert len(result) == len(expected)

    for i in range(len(result)):
        assert result[i] == expected[i]


@pytest.mark.parametrize(
    ("input_geoms", "expected"),
    [
        pytest.param(
            [box(0, 0, 10, 10)],
            [box(0, 0, 10, 10)],
            id="valid_polygon_is_kept",
        ),
        pytest.param(
            [
                Polygon(
                    box(0, 0, 100, 100).exterior,
                    holes=[[(99, 45), (101, 50), (99, 55)]],
                )
            ],
            [
                Polygon(
                    [
                        (100.03, 54.936),
                        (100.053, 54.855),
                        (100.972, 50.095),
                        (100.981, 50),
                        (100.972, 49.905),
                        (100.053, 45.145),
                        (100.03, 45.064),
                        (100, 45),
                        (100, 0),
                        (0, 0),
                        (0, 100),
                        (100, 100),
                        (100, 55),
                    ],
                    holes=[
                        [
                            (99.096, 45.461),
                            (99.972, 50),
                            (99.096, 54.539),
                            (99, 54.653),
                            (99, 45.347),
                        ]
                    ],
                )
            ],
            id="self_intersection",
        ),
        pytest.param(
            [
                box(0, 0, 10, 10),
                Polygon(
                    box(0, 0, 100, 100).exterior,
                    holes=[[(99, 45), (101, 50), (99, 55)]],
                ),
                box(20, 20, 30, 30),
            ],
            [
                box(0, 0, 10, 10),
                Polygon(
                    [
                        (100.03, 54.936),
                        (100.053, 54.855),
                        (100.972, 50.095),
                        (100.981, 50),
                        (100.972, 49.905),
                        (100.053, 45.145),
                        (100.03, 45.064),
                        (100, 45),
                        (100, 0),
                        (0, 0),
                        (0, 100),
                        (100, 100),
                        (100, 55),
                    ],
                    holes=[
                        [
                            (99.096, 45.461),
                            (99.972, 50),
                            (99.096, 54.539),
                            (99, 54.653),
                            (99, 45.347),
                        ]
                    ],
                ),
                box(20, 20, 30, 30),
            ],
            id="mixed_valid_and_invalid",
        ),
        pytest.param(
            [Polygon([(0, 0), (1, 1), (2, 2), (0, 0)])],
            [Polygon([(0, 0), (1, 1), (2, 2), (0, 0)])],
            id="no_repaired_polygons",
        ),
        pytest.param(
            [],
            [],
            id="empty_input",
        ),
    ],
)
def test_make_valid_merge_parts(
    input_geoms: list[Polygon],
    expected: list[Polygon],
):
    result = make_valid_merge_parts(np.array(input_geoms, dtype=object))

    assert len(result) == len(expected)

    for i in range(len(result)):
        assert result[i].equals_exact(expected[i], tolerance=0.001)


@pytest.mark.parametrize(
    ("polygon", "kwargs", "expected"),
    [
        pytest.param(Polygon(), {}, LineString(), id="empty"),
        pytest.param(
            CENTERLINE_TEST_RECTANGLE,
            {},
            LineString([(1, 1), (19, 1)]),
            id="rectangle",
        ),
        pytest.param(
            CENTERLINE_TEST_RECTANGLE,
            {"segmentize_by": 0.5},
            LineString([(1, 1), (19, 1)]),
            id="explicit_segmentize",
        ),
        pytest.param(
            CENTERLINE_TEST_RECTANGLE,
            {"segmentize_by": 0},
            LineString(),
            id="without_segmentize_is_empty",
        ),
        pytest.param(
            Polygon([(7_600_000, 0), (7_600_020, 0), (7_600_020, 2), (7_600_000, 2)]),
            {},
            LineString([(7_600_001, 1), (7_600_019, 1)]),
            id="large_coordinates",
        ),
        pytest.param(
            CENTERLINE_TEST_RECTANGLE,
            {"segmentize_by": 0.5, "prune_branches_shorter_than": 1000},
            LineString([(1, 1), (19, 1)]),
            id="prune_threshold_larger_than_everything_keeps_longest_chain",
        ),
        pytest.param(
            CENTERLINE_TEST_RECTANGLE,
            {"segmentize_by": 0.5, "prune_branches_shorter_than": 0},
            MultiLineString(
                [
                    [(19, 1), (19.75, 1.75)],
                    [(19, 1), (19.75, 0.25)],
                    [(1, 1), (19, 1)],
                    [(0.25, 1.75), (1, 1)],
                    [(0.25, 0.25), (1, 1)],
                ]
            ),
            id="no_prune_keeps_corner_branches",
        ),
        pytest.param(
            Polygon([(0, 0), (10, 3), (20, 0), (20, 2), (10, 5), (0, 2)]),
            {
                "segmentize_by": 5,
                "prune_branches_shorter_than": 0,
                "simplify_tolerance": 0,
            },
            LineString(
                [
                    (1.5167, 1),
                    (1.8167, 2),
                    (4.85, 2),
                    (5.15, 3),
                    (8.1833, 3),
                    (8.4833, 4),
                    (11.5167, 4),
                    (11.8167, 3),
                    (14.85, 3),
                    (15.15, 2),
                    (18.1833, 2),
                    (18.4833, 1),
                ]
            ),
            id="no_simplification",
        ),
        pytest.param(
            Polygon([(0, 0), (10, 3), (20, 0), (20, 2), (10, 5), (0, 2)]),
            {
                "segmentize_by": 5,
                "prune_branches_shorter_than": 0,
                "simplify_tolerance": 0.5,
            },
            LineString(
                [
                    (1.5167, 1),
                    (1.8167, 2),
                    (8.1833, 3),
                    (8.4833, 4),
                    (14.85, 3),
                    (15.15, 2),
                    (18.1833, 2),
                    (18.4833, 1),
                ]
            ),
            id="small_simplify_tolerance_removes_only_minor_vertices",
        ),
        pytest.param(
            Polygon([(0, 0), (10, 3), (20, 0), (20, 2), (10, 5), (0, 2)]),
            {
                "segmentize_by": 5,
                "prune_branches_shorter_than": 0,
                "simplify_tolerance": 5,
            },
            LineString([(1.5167, 1), (18.4833, 1)]),
            id="simplify_tolerance_works",
        ),
        pytest.param(
            Polygon(
                [(0, 0), (30, 0), (30, 2), (16, 2), (16, 3), (15, 3), (15, 2), (0, 2)]
            ),
            {"segmentize_by": 0.5, "prune_branches_shorter_than": 2},
            LineString([(1, 1), (29, 1)]),
            id="short_branches_pruned",
        ),
        pytest.param(
            Polygon(
                [(0, 0), (30, 0), (30, 2), (16, 2), (16, 3), (15, 3), (15, 2), (0, 2)]
            ),
            {"segmentize_by": 0.5, "prune_branches_shorter_than": 0},
            MultiLineString(
                [
                    [(29, 1), (29.75, 1.75)],
                    [(29, 1), (29.75, 0.25)],
                    [(15.5, 2.5), (15.75, 2.75)],
                    [(15.5, 1.0625), (29, 1)],
                    [(15.5, 1.0625), (15.5, 2.5)],
                    [(15.25, 2.75), (15.5, 2.5)],
                    [(1, 1), (15.5, 1.0625)],
                    [(0.25, 1.75), (1, 1)],
                    [(0.25, 0.25), (1, 1)],
                ]
            ),
            id="short_branches_not_pruned",
        ),
        pytest.param(
            Polygon(
                [
                    (-26.712, -93.8412),
                    (-20.8276, -73.1509),
                    (-10.4069, -36.5108),
                    (-0.0193, 0.0128),
                    (-0.0077, 0.0471),
                    (-0.0145, 0.0115),
                    (-9.6745, -40.2005),
                    (-17.7667, -73.8862),
                    (-20.3031, -84.4444),
                    (-29.0683, -120.9317),
                    (-33.2324, -116.7676),
                    (-26.712, -93.8412),
                ]
            ),
            {
                "segmentize_by": 5,
                "prune_branches_shorter_than": 50,
                "simplify_tolerance": 5,
            },
            MultiLineString(
                [
                    [(-0.6178, -2.2065), (-0.0122, 0.0295)],
                    [(-28.8022, -118.5836), (-13.5233, -48.0007)],
                ]
            ),
            id="close_vertices_create_fragment",
        ),
        pytest.param(
            Polygon(
                [
                    (-26.712, -93.8412),
                    (-20.8276, -73.1509),
                    (-10.4069, -36.5108),
                    (-0.0193, 0.0128),
                    (-0.0077, 0.0471),
                    (-0.0145, 0.0115),
                    (-9.6745, -40.2005),
                    (-17.7667, -73.8862),
                    (-20.3031, -84.4444),
                    (-29.0683, -120.9317),
                    (-33.2324, -116.7676),
                    (-26.712, -93.8412),
                ]
            ),
            {
                "segmentize_by": 5,
                "prune_branches_shorter_than": 50,
                "simplify_tolerance": 5,
                "merge_vertices_closer_than": 0.1,
            },
            LineString([(-28.8022, -118.5836), (-13.5233, -48.0007)]),
            id="merge_vertices_closer_than_removes_fragment",
        ),
    ],
)
def test_centerline(
    polygon: Polygon,
    kwargs: dict,
    expected: LineString | MultiLineString,
):
    result = centerline(polygon, **kwargs)

    assert result.equals_exact(expected, tolerance=0.001)


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        pytest.param(
            [
                LineString([(0, 1), (2, 3), (4, 5)]),
                LineString([(8, 9), (6, 7)]),
            ],
            [[Point(0, 1), Point(4, 5)], [Point(8, 9), Point(6, 7)]],
            id="preserves_line_order_and_direction",
        ),
        pytest.param(
            [LineString([(0, 1, 2), (3, 4, 5)])],
            [[Point(0, 1), Point(3, 4)]],
            id="drops_z",
        ),
        pytest.param(
            [LineString([(0, 0), (1, 0), (1, 1), (0, 0)])],
            [[Point(0, 0), Point(0, 0)]],
            id="closed_line",
        ),
        pytest.param(
            [LineString()],
            [[None, None]],
            id="empty_line",
        ),
        pytest.param([], [], id="empty_array"),
    ],
)
def test_get_end_points(
    lines: list[LineString],
    expected: list[list[Point | None]],
):
    result = get_end_points(np.array(lines, dtype=object))

    np.testing.assert_array_equal(
        result,
        np.array(expected, dtype=object).reshape(-1, 2),
    )


@pytest.mark.parametrize(
    (
        "lines",
        "extend_to",
        "extend_start",
        "extend_end",
        "kwargs",
        "expected",
    ),
    [
        pytest.param(
            [LineString([(0, 0), (1, 0)])],
            LineString([(-2, -20), (-2, 20)]),
            [True],
            [False],
            {},
            [LineString([(-2, 0), (0, 0), (1, 0)])],
            id="start_to_single_geometry",
        ),
        pytest.param(
            [LineString([(0, 0), (1, 0)])],
            np.array(
                [LineString([(-2, -20), (-2, 20)]), LineString([(3, -20), (3, 20)])],
                dtype=object,
            ),
            [False],
            [True],
            {},
            [LineString([(0, 0), (1, 0), (3, 0)])],
            id="end_to_nearest_of_targets",
        ),
        pytest.param(
            [LineString([(0, 0), (1, 0)])],
            np.array(
                [LineString([(-2, -20), (-2, 20)]), LineString([(3, -20), (3, 20)])],
                dtype=object,
            ),
            [True],
            [True],
            {},
            [LineString([(-2, 0), (0, 0), (1, 0), (3, 0)])],
            id="each_end_to_its_own_nearest_target",
        ),
        pytest.param(
            [
                LineString([(0, 5), (1, 5)]),
                LineString([(0, 10), (1, 10)]),
                LineString([(0, 0), (1, 0)]),
            ],
            np.array(
                [LineString([(-2, -20), (-2, 20)]), LineString([(3, -20), (3, 20)])],
                dtype=object,
            ),
            [False, False, True],
            [True, False, True],
            {},
            [
                LineString([(0, 5), (1, 5), (3, 5)]),
                LineString([(0, 10), (1, 10)]),
                LineString([(-2, 0), (0, 0), (1, 0), (3, 0)]),
            ],
            id="lines_extended_independently",
        ),
        pytest.param(
            [LineString([(0, 0), (1, 0)])],
            LineString([(-2, -20), (-2, 20)]),
            [False],
            [False],
            {},
            [LineString([(0, 0), (1, 0)])],
            id="no_ends_requested",
        ),
        pytest.param(
            [LineString([(0, 0), (1, 0)])],
            np.array([], dtype=object),
            [True],
            [True],
            {},
            [LineString([(0, 0), (1, 0)])],
            id="no_targets",
        ),
        pytest.param(
            [LineString([(0, 0), (1, 0), (1, 1), (0, 0)])],
            Point(5, 0),
            [True],
            [True],
            {},
            [LineString([(0, 0), (1, 0), (1, 1), (0, 0)])],
            id="closed_line_not_extended",
        ),
        pytest.param(
            [LineString([(0, 0), (1, 0)])],
            LineString([(1, -1), (1, 1)]),
            [False],
            [True],
            {},
            [LineString([(0, 0), (1, 0)])],
            id="end_already_on_target",
        ),
        pytest.param(
            [LineString([(0, 0), (-1, 1), (1, 1), (2, 0)])],
            LineString([(-5, 3), (5, 3)]),
            [True],
            [True],
            {},
            [LineString([(0, 0), (-1, 1), (1, 1), (2, 0), (2, 3)])],
            id="extension_crossing_line_skipped",
        ),
        pytest.param(
            [LineString([(0, 0), (1, 0)])],
            np.array(
                [LineString([(-2, -20), (-2, 20)]), LineString([(2, -20), (2, 20)])],
                dtype=object,
            ),
            [True],
            [True],
            {"length_tolerance": 1.5},
            [LineString([(0, 0), (1, 0), (2, 0)])],
            id="extension_longer_than_tolerance_skipped",
        ),
        pytest.param(
            [LineString([(0, 0), (1, 0)])],
            LineString([(-2, -20), (-2, 20)]),
            [True],
            [False],
            {"disallow_non_simple": True},
            [LineString([(-2, 0), (0, 0), (1, 0)])],
            id="simple_extension_allowed_without_warning",
        ),
        pytest.param(
            [LineString([(0, 0), (0, -1), (1, -1), (1, 0)])],
            Point(2, 0),
            [True],
            [False],
            {},
            [LineString([(1, 0), (1, -1), (0, -1), (0, 0), (2, 0)])],
            id="non_simple_extension_allowed",
        ),
        pytest.param(
            [LineString([(0, 0, 5), (1, 0, 6)])],
            np.array(
                [LineString([(-2, -20), (-2, 20)]), LineString([(3, -20), (3, 20)])],
                dtype=object,
            ),
            [True],
            [True],
            {},
            [LineString([(-2, 0, 5), (0, 0, 5), (1, 0, 6), (3, 0, 6)])],
            id="3d_extension_has_z_of_its_end",
        ),
        pytest.param(
            [LineString([(0, 5), (1, 5)]), LineString([(0, 0, 5), (1, 0, 6)])],
            np.array(
                [LineString([(-2, -20), (-2, 20)]), LineString([(3, -20), (3, 20)])],
                dtype=object,
            ),
            [False, True],
            [True, False],
            {},
            [
                LineString([(0, 5), (1, 5), (3, 5)]),
                LineString([(-2, 0, 5), (0, 0, 5), (1, 0, 6)]),
            ],
            id="2d_and_3d_lines_mixed",
        ),
        pytest.param(
            [LineString([(0, 0), (1, 0)])],
            Point(3, 1),
            [False],
            [True],
            {"maximum_turn_angle": 90},
            [LineString([(0, 0), (1, 0), (3, 1)])],
            id="turn_angle_under_maximum_extends",
        ),
        pytest.param(
            [LineString([(0, 0), (1, 0)])],
            Point(0, 3),
            [False],
            [True],
            {"maximum_turn_angle": 90},
            [LineString([(0, 0), (1, 0)])],
            id="turn_angle_over_maximum_skipped",
        ),
        pytest.param(
            [LineString([(0, 0), (1, 0)])],
            Point(-3, 1),
            [True],
            [False],
            {"maximum_turn_angle": 45},
            [LineString([(-3, 1), (0, 0), (1, 0)])],
            id="turn_angle_measured_from_start",
        ),
        pytest.param(
            [LineString([(0, 0), (1, 0)]), LineString([(0, 5), (1, 5)])],
            LineString([(-1, -10), (-1, 10)]),
            [True, False],
            [True, True],
            {"maximum_turn_angle": 90},
            [
                LineString([(-1, 0), (0, 0), (1, 0)]),
                LineString([(0, 5), (1, 5)]),
            ],
            id="only_sharp_ends_skipped",
        ),
        pytest.param(
            [LineString([(0, 0), (1, 0)]), LineString([(0, 5), (1, 5)])],
            np.array(
                [
                    [Point(-1, 0), Point(3, 0)],
                    [Point(-2, 9), None],
                ],
                dtype=object,
            ),
            [True, True],
            [True, False],
            {},
            [
                LineString([(-1, 0), (0, 0), (1, 0), (3, 0)]),
                LineString([(-2, 9), (0, 5), (1, 5)]),
            ],
            id="separate_target_for_each_end",
        ),
    ],
)
def test_extend_lines_to_nearest(
    lines: list[LineString],
    extend_to: BaseGeometry | np.ndarray,
    extend_start: list[bool],
    extend_end: list[bool],
    kwargs: dict,
    expected: list[LineString],
):
    input_lines = np.array(lines, dtype=object)

    # Turn warnings to errors to assert that no warnings are raised in these cases
    with catch_warnings(category=UserWarning, action="error"):
        result = extend_lines_to_nearest(
            input_lines,
            extend_to,
            extend_start=np.array(extend_start),
            extend_end=np.array(extend_end),
            **kwargs,
        )

    assert result.tolist() == expected
    assert input_lines.tolist() == lines  # Check that input array is unchanged


def test_extend_lines_to_nearest_warns_on_non_simple():
    lines = np.array(
        [
            LineString([(0, 0), (0, -1), (1, -1), (1, 0)]),
            LineString([(0, 5), (1, 5)]),
        ],
        dtype=object,
    )

    with pytest.warns(
        UserWarning,
        match=re.escape("Extension created non-simple lines. Keeping the originals."),
    ):
        result = extend_lines_to_nearest(
            lines,
            np.array([Point(2, 0), LineString([(-2, 4), (-2, 6)])], dtype=object),
            extend_start=np.array([True, True]),
            extend_end=np.array([False, False]),
            disallow_non_simple=True,
        )

    expected = [lines[0], LineString([(-2, 5), (0, 5), (1, 5)])]
    assert result.tolist() == expected


def test_extend_lines_to_nearest_warns_on_merge_failure():
    lines = np.array([LineString(), LineString([(0, 0), (1, 0)])], dtype=object)

    with pytest.warns(
        UserWarning,
        match=re.escape("Merge result(s) was not a LineString. Keeping the originals."),
    ):
        result = extend_lines_to_nearest(
            lines,
            LineString([(-2, -20), (-2, 20)]),
            extend_start=np.array([True, True]),
            extend_end=np.array([True, False]),
        )

    expected = [LineString(), LineString([(-2, 0), (0, 0), (1, 0)])]
    assert result.tolist() == expected


@pytest.mark.parametrize(
    (
        "geoms",
        "grid_size",
        "expected_postgis_pre_3_6",
        "expected_geos",
    ),
    [
        pytest.param(
            [Point(7.789, -7.789), Point(0.0, 0.0)],
            0.1,
            [Point(7.800000000000001, -7.800000000000001), Point(0.0, 0.0)],
            [Point(7.8, -7.8), Point(0.0, 0.0)],
            id="decimeters",
        ),
        pytest.param(
            [Point(7.789, 1.234, 9.876)],
            0.01,
            [Point(7.79, 1.23, 9.88)],
            [Point(7.79, 1.23, 9.88)],
            id="centimeters_3d",
        ),
        pytest.param(
            [Point(7.789, 4.4, 5.6)],
            1,
            [Point(8.0, 4.0, 6.0)],
            [Point(8.0, 4.0, 6.0)],
            id="meters_3d",
        ),
        pytest.param(
            [Point(12.0, 18.0, 24.0)],
            10,
            [Point(10.0, 20.0, 20.0)],
            [Point(10.0, 20.0, 20.0)],
            id="decameters_3d",
        ),
        pytest.param(
            [Point(0.13, 0.37, 0.62)],
            0.25,
            [Point(0.25, 0.25, 0.5)],
            [Point(0.25, 0.25, 0.5)],
            id="quarter_units_3d",
        ),
        pytest.param(
            [Point(235557.167, 6711231.685, 2.756)],
            0.001,
            [Point(235557.16700000002, 6711231.6850000005, 2.7560000000000002)],
            [Point(235557.167, 6711231.685, 2.756)],
            id="utm_1ulp_precision",
        ),
        pytest.param(
            [Point(0.0005, 0.0025, 0.0045)],
            0.001,
            [Point(0.0, 0.002, 0.004)],
            [Point(0.001, 0.003, 0.005)],
            id="midpoint_ties",
        ),
        pytest.param(
            [
                LineString(
                    [
                        (0.0001, 0.0001, 1.0001),
                        (0.0002, 0.0002, 1.0002),
                        (1.0, 1.0, 2.0),
                    ]
                )
            ],
            0.001,
            [LineString([(0.0, 0.0, 1.0), (1.0, 1.0, 2.0)])],
            [LineString([(0.0, 0.0, 1.0), (1.0, 1.0, 2.0)])],
            id="repeated_vertices",
        ),
        pytest.param(
            [
                Polygon(
                    [
                        (0.0001, 0.0001, 1.0006),
                        (10.0, 0.0, 2.0006),
                        (10.0, 10.0, 3.0006),
                        (0.0, 10.0, 4.0006),
                        (0.0001, 0.0001, 1.0006),
                    ],
                    [
                        [
                            (2.0004, 2.0004, 5.0006),
                            (4.0, 2.0, 6.0006),
                            (4.0, 4.0, 7.0006),
                            (2.0, 4.0, 8.0006),
                            (2.0004, 2.0004, 5.0006),
                        ]
                    ],
                )
            ],
            0.001,
            [
                Polygon(
                    [
                        (0.0, 0.0, 1.0010000000000001),
                        (10.0, 0.0, 2.001),
                        (10.0, 10.0, 3.001),
                        (0.0, 10.0, 4.001),
                        (0.0, 0.0, 1.0010000000000001),
                    ],
                    [
                        [
                            (2.0, 2.0, 5.001),
                            (4.0, 2.0, 6.001),
                            (4.0, 4.0, 7.001),
                            (2.0, 4.0, 8.001),
                            (2.0, 2.0, 5.001),
                        ]
                    ],
                )
            ],
            [
                Polygon(
                    [
                        (0.0, 10.0, 4.001),
                        (10.0, 10.0, 3.001),
                        (10.0, 0.0, 2.001),
                        (0.0, 0.0, 1.001),
                        (0.0, 10.0, 4.001),
                    ],
                    [
                        [
                            (4.0, 2.0, 6.001),
                            (4.0, 4.0, 7.001),
                            (2.0, 4.0, 8.001),
                            (2.0, 2.0, 5.001),
                            (4.0, 2.0, 6.001),
                        ]
                    ],
                )
            ],
            id="inner_ring",
        ),
        pytest.param(
            [
                Polygon(
                    [
                        (0.0, 0.0, 1.1116),
                        (1.0, 0.0, 2.2226),
                        (1.0, 1.0, 3.3336),
                        (0.5, 0.0004, 4.4446),
                        (0.0, 1.0, 5.5556),
                        (0.0, 0.0, 1.1116),
                    ]
                )
            ],
            0.001,
            [
                Polygon(
                    [
                        (0.0, 0.0, 1.112),
                        (1.0, 0.0, 2.223),
                        (1.0, 1.0, 3.334),
                        (0.5, 0.0, 4.445),
                        (0.0, 1.0, 5.556),
                        (0.0, 0.0, 1.112),
                    ]
                )
            ],
            [
                MultiPolygon(
                    [
                        Polygon(
                            [
                                (0.0, 0.0, 1.112),
                                (0.0, 1.0, 5.556),
                                (0.5, 0.0, 4.445),
                                (0.0, 0.0, 1.112),
                            ]
                        ),
                        Polygon(
                            [
                                (1.0, 1.0, 3.334),
                                (1.0, 0.0, 2.223),
                                (0.5, 0.0, 4.445),
                                (1.0, 1.0, 3.334),
                            ]
                        ),
                    ]
                )
            ],
            id="pinched_polygon_3d",
        ),
        pytest.param(
            [Point(1.234, 5.678), Point(1.234, 5.678, 9.101), Point(), None],
            0.1,
            [
                Point(1.2000000000000002, 5.7),
                Point(1.2000000000000002, 5.7, 9.1),
                Point(),
                None,
            ],
            [Point(1.2, 5.7), Point(1.2, 5.7, 9.1), Point(), None],
            id="mixed",
        ),
        pytest.param(
            [
                MultiPoint([(0.12, 0.34, 0.56), (1.78, 2.91, 3.45)]),
                MultiLineString(
                    [[(0.12, 0.34), (1.78, 2.91)], [(3.11, 4.89), (5.01, 6.99)]]
                ),
                GeometryCollection(
                    [
                        Point(1.234, 5.678, 9.101),
                        LineString([(0.12, 0.34), (0.56, 0.78)]),
                    ]
                ),
            ],
            0.1,
            [
                MultiPoint(
                    [
                        (0.1, 0.30000000000000004, 0.6000000000000001),
                        (1.8, 2.9000000000000004, 3.4000000000000004),
                    ]
                ),
                MultiLineString(
                    [
                        [(0.1, 0.30000000000000004), (1.8, 2.9000000000000004)],
                        [(3.1, 4.9), (5.0, 7.0)],
                    ]
                ),
                GeometryCollection(
                    [
                        Point(1.2000000000000002, 5.7, 9.1),
                        LineString(
                            [(0.1, 0.30000000000000004), (0.6000000000000001, 0.8)]
                        ),
                    ]
                ),
            ],
            [
                MultiPoint([(0.1, 0.3, 0.6), (1.8, 2.9, 3.5)]),
                MultiLineString([[(0.1, 0.3), (1.8, 2.9)], [(3.1, 4.9), (5.0, 7.0)]]),
                GeometryCollection(
                    [
                        Point(1.2, 5.7, 9.1),
                        LineString([(0.1, 0.3), (0.6, 0.8)]),
                    ]
                ),
            ],
            id="multi_and_collection",
        ),
        pytest.param([], 0.5, [], [], id="empty"),
    ],
)
def test_snap_to_grid(
    geoms: list[BaseGeometry | None],
    grid_size: float,
    expected_postgis_pre_3_6: list[BaseGeometry | None],
    expected_geos: list[BaseGeometry | None],
):
    for mode, expected in (
        ("postgis_pre_3_6", expected_postgis_pre_3_6),
        ("geos", expected_geos),
    ):
        actual = snap_to_grid(np.array(geoms), grid_size, mode=mode)
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected, strict=True):
            assert (a is None and e is None) or equals_identical(a, e)


@pytest.mark.parametrize("mode", ["postgis", "postgis_pre_3_6", "geos"])
@pytest.mark.parametrize(
    "geom",
    [
        pytest.param(Point(-0.0003, -0.0002, -0.0004), id="point_3d"),
        pytest.param(Point(-0.0003, 1.0), id="point_2d"),
        pytest.param(
            Polygon([(-0.0001, 0.0, -0.0003), (1.0, 0.0, 1.0), (1.0, 1.0, -0.0)]),
            id="polygon_3d",
        ),
        pytest.param(LineString([(-0.0, 0.0), (1.0, -0.0)]), id="negative_zero_input"),
    ],
)
def test_snap_to_grid_values_rounding_to_zero_returns_positive_zero(
    geom: BaseGeometry,
    mode: Literal["postgis", "postgis_pre_3_6", "geos"],
):
    snapped = snap_to_grid(np.array([geom]), 0.001, mode=mode)

    coords = get_coordinates(snapped, include_z=True)
    assert not np.any(np.signbit(coords[~np.isnan(coords)]))


@pytest.mark.parametrize("mode", ["postgis", "postgis_pre_3_6"])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        pytest.param(
            Polygon([(0.0001, 0.0001), (0.0002, 0.0001), (0.0002, 0.0002)]),
            Polygon(),
            id="polygon_smaller_than_grid",
        ),
        pytest.param(
            Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 0.0002)]),
            Polygon(),
            id="sliver_polygon",
        ),
        pytest.param(
            Polygon(
                [
                    (0.0, 0.0, 1.0),
                    (10.0, 0.0, 1.0),
                    (10.0, 10.0, 1.0),
                    (0.0, 10.0, 1.0),
                ],
                [[(1.0, 1.0, 1.0), (1.0002, 1.0, 1.0), (1.0002, 1.0002, 1.0)]],
            ),
            Polygon(
                [(0.0, 0.0, 1.0), (10.0, 0.0, 1.0), (10.0, 10.0, 1.0), (0.0, 10.0, 1.0)]
            ),
            id="collapsing_hole",
        ),
        pytest.param(
            LineString([(0.0, 0.0), (0.0002, 0.0001)]),
            LineString(),
            id="line",
        ),
        pytest.param(
            MultiPolygon(
                [
                    Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]),
                    Polygon([(5.0, 5.0), (5.0002, 5.0), (5.0002, 5.0002)]),
                ]
            ),
            MultiPolygon([Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)])]),
            id="multipolygon_part",
        ),
        pytest.param(
            GeometryCollection(
                [
                    Point(3.0, 3.0),
                    LineString([(0.0, 0.0), (0.0001, 0.0)]),
                ]
            ),
            GeometryCollection([Point(3.0, 3.0)]),
            id="collection_part",
        ),
    ],
)
def test_snap_to_grid_postgis_collapsing_parts_are_removed(
    geom: BaseGeometry,
    expected: BaseGeometry,
    mode: Literal["postgis", "postgis_pre_3_6"],
):
    snapped = snap_to_grid(np.array([geom]), 0.001, mode=mode)

    assert equals_identical(snapped[0], expected)


def _ridge_set(vertices: np.ndarray, ridges: np.ndarray) -> set[frozenset]:
    return {
        frozenset(tuple(np.round(vertices[i], 6)) for i in ridge) for ridge in ridges
    }


@pytest.mark.parametrize(
    "points",
    [
        pytest.param(
            np.random.default_rng(0).random((200, 2)) * 100,
            id="random_points",
        ),
        pytest.param(
            np.array([(x, y) for x in range(6) for y in range(4)], dtype=float),
            id="grid_with_cocircular_points",
        ),
        pytest.param(
            np.array([(0, 0), (20, 0), (20, 10), (0, 10)], dtype=float),
            id="rectangle_has_no_finite_ridges",
        ),
    ],
)
def test_centerline_voronoi_ridges_matches_scipy_voronoi(points: np.ndarray):
    voronoi = Voronoi(points)
    expected_ridges = np.array(
        [ridge for ridge in voronoi.ridge_vertices if -1 not in ridge],
        dtype=int,
    ).reshape(-1, 2)

    vertices, ridges = _centerline_voronoi_ridges(points)

    assert _ridge_set(vertices, ridges) == _ridge_set(voronoi.vertices, expected_ridges)


@pytest.mark.parametrize(
    ("node_coords", "edges", "expected"),
    [
        pytest.param(
            [(0, 0), (10, 0)],
            [(0, 1)],
            LineString([(0, 0), (10, 0)]),
            id="single_edge",
        ),
        pytest.param(
            [(0, 0), (10, 0), (20, 5), (30, 5), (40, 0)],
            [(0, 1), (1, 2), (2, 3), (3, 4)],
            LineString([(0, 0), (10, 0), (20, 5), (30, 5), (40, 0)]),
            id="path",
        ),
        pytest.param(
            [(0, 0), (10, 0), (20, 5), (30, 5), (40, 0)],
            [(3, 2), (0, 1), (4, 3), (2, 1)],
            LineString([(0, 0), (10, 0), (20, 5), (30, 5), (40, 0)]),
            id="path_shuffled_and_reversed",
        ),
        pytest.param(
            [(0, 0), (10, 0), (20, 0), (30, 0), (25, 10), (30, 20), (25, -10)],
            [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5), (2, 6)],
            MultiLineString(
                [
                    LineString([(0, 0), (10, 0), (20, 0)]),
                    LineString([(20, 0), (30, 0)]),
                    LineString([(20, 0), (25, 10), (30, 20)]),
                    LineString([(20, 0), (25, -10)]),
                ],
            ),
            id="junction",
        ),
        pytest.param(
            [(0, 0), (10, 0), (10, 10), (0, 10)],
            [(0, 1), (1, 2), (2, 3), (3, 0)],
            LineString([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]),
            id="closed_loop",
        ),
        pytest.param(
            [(0, 0), (10, 0), (10, 10), (0, 10), (20, 10), (30, 10)],
            [(0, 1), (1, 2), (2, 3), (3, 0), (2, 4), (4, 5)],
            MultiLineString(
                [
                    LineString([(10, 10), (0, 10), (0, 0), (10, 0), (10, 10)]),
                    LineString([(10, 10), (20, 10), (30, 10)]),
                ],
            ),
            id="closed_loop_with_tail",
        ),
        pytest.param(
            # Like a river splitting around an island and joining again
            [(0, 0), (10, 0), (20, 5), (30, 0), (20, -5), (40, 0)],
            [(0, 1), (1, 2), (2, 3), (1, 4), (4, 3), (3, 5)],
            MultiLineString(
                [
                    LineString([(0, 0), (10, 0)]),
                    LineString([(10, 0), (20, 5), (30, 0)]),
                    LineString([(10, 0), (20, -5), (30, 0)]),
                    LineString([(30, 0), (40, 0)]),
                ],
            ),
            id="split_around_island",
        ),
        pytest.param(
            [(10, 0), (0, 5), (0, -5), (20, 5), (20, -5)],
            [(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)],
            MultiLineString(
                [
                    LineString([(10, 0), (0, 5), (0, -5), (10, 0)]),
                    LineString([(10, 0), (20, 5), (20, -5), (10, 0)]),
                ],
            ),
            id="two_loops_sharing_a_node",
        ),
        pytest.param(
            [(0, 0), (10, 0), (20, 0), (0, 20), (10, 20), (5, 30), (30, 0), (40, 0)],
            [(0, 1), (1, 2), (3, 4), (4, 5), (5, 3), (6, 7)],
            MultiLineString(
                [
                    LineString([(0, 0), (10, 0), (20, 0)]),
                    LineString([(0, 20), (10, 20), (5, 30), (0, 20)]),
                    LineString([(30, 0), (40, 0)]),
                ],
            ),
            id="separate_components",
        ),
    ],
)
def test_chains_to_lines(
    node_coords: list[tuple[float, float]],
    edges: list[tuple[int, int]],
    expected: LineString | MultiLineString,
):
    start_nodes, end_nodes = np.array(edges).T
    chain_ids, degree, _ = label_chains(start_nodes, end_nodes)

    result = _chains_to_lines(
        start_nodes,
        end_nodes,
        np.array(node_coords, dtype=float),
        chain_ids,
        degree,
    )

    assert equals_exact(
        normalize(result),
        normalize(expected),
        tolerance=0,
    )


@pytest.mark.parametrize(
    ("coverage", "priorities", "gap_width", "expected"),
    [
        pytest.param(
            [box(0, 1, 5, 5), box(5.5, 1, 10, 5), box(0, 0, 10, 1), box(0, 5, 10, 6)],
            [2, 1, 3, 3],
            1.0,
            [box(0, 1, 5, 5), box(5, 1, 10, 5), box(0, 0, 10, 1), box(0, 5, 10, 6)],
            id="gap_goes_to_lowest_priority",
        ),
        pytest.param(
            [box(0, 1, 5, 5), box(5.5, 1, 10, 5), box(0, 0, 10, 1), box(0, 5, 10, 6)],
            [1, 1, 1, 1],
            1.0,
            [box(0, 1, 5.5, 5), box(5.5, 1, 10, 5), box(0, 0, 10, 1), box(0, 5, 10, 6)],
            id="priority_tie_goes_to_largest_area",
        ),
        pytest.param(
            [box(0, 1, 5, 5), box(5.5, 1, 10, 5), box(0, 0, 10, 1), box(0, 5, 10, 6)],
            None,
            1.0,
            [box(0, 1, 5.5, 5), box(5.5, 1, 10, 5), box(0, 0, 10, 1), box(0, 5, 10, 6)],
            id="no_priority_goes_to_largest_area",
        ),
        pytest.param(
            [box(0, 1, 5, 5), box(5.5, 1, 10, 5), box(0, 0, 10, 1), box(0, 5, 10, 6)],
            [2, 1, 3, 3],
            0.4,
            [box(0, 1, 5, 5), box(5.5, 1, 10, 5), box(0, 0, 10, 1), box(0, 5, 10, 6)],
            id="wider_gap_is_kept",
        ),
        pytest.param(
            [
                box(0, 1, 5, 5),
                box(5.5, 1, 10, 5),
                box(10.5, 1, 15, 5),
                box(0, 0, 15, 1),
                box(0, 5, 15, 6),
            ],
            [1, 2, 1, 3, 3],
            1.0,
            [
                box(0, 1, 5.5, 5),
                box(5.5, 1, 10, 5),
                box(10, 1, 15, 5),
                box(0, 0, 15, 1),
                box(0, 5, 15, 6),
            ],
            id="gaps_go_to_different_polygons",
        ),
        pytest.param(
            [Polygon(box(0, 0, 10, 10).exterior, [box(4, 4, 4.5, 6).exterior])],
            [1],
            1.0,
            [Polygon(box(0, 0, 10, 10).exterior, [box(4, 4, 4.5, 6).exterior])],
            id="hole_of_single_polygon_is_kept",
        ),
        pytest.param(
            [box(0, 0, 5, 5), box(5.5, 0, 10, 5), box(0, 5, 10, 6)],
            [1, 2, 3],
            1.0,
            [box(0, 0, 5, 5), box(5.5, 0, 10, 5), box(0, 5, 10, 6)],
            id="unenclosed_gap_is_kept",
        ),
        pytest.param(
            [
                Polygon(box(0, 0, 10, 10).exterior, [box(3, 3, 7, 7).exterior]),
                box(3.3, 3.3, 6.7, 6.7),
            ],
            [2, 1],
            1.0,
            [
                Polygon(box(0, 0, 10, 10).exterior, [box(3, 3, 7, 7).exterior]),
                box(3, 3, 7, 7),
            ],
            id="gap_around_island_goes_to_lowest_priority",
        ),
        pytest.param(
            [
                Polygon(box(0, 0, 10, 10).exterior, [box(3, 3, 7, 7).exterior]),
                Polygon(box(3.3, 3.3, 6.7, 6.7).exterior, [box(4, 4, 6, 6).exterior]),
                box(4.2, 4.2, 5.8, 5.8),
            ],
            [3, 1, 2],
            1.0,
            [
                Polygon(box(0, 0, 10, 10).exterior, [box(3, 3, 7, 7).exterior]),
                Polygon(box(3, 3, 7, 7).exterior, [box(4.2, 4.2, 5.8, 5.8).exterior]),
                box(4.2, 4.2, 5.8, 5.8),
            ],
            id="gaps_around_nested_islands_are_filled",
        ),
        pytest.param(
            [
                Polygon(box(0, 0, 20, 20).exterior, [box(2, 2, 18, 18).exterior]),
                Polygon(
                    box(2.3, 2.3, 17.7, 17.7).exterior,
                    [box(4.3, 4.3, 15.7, 15.7).exterior],
                ),
                Polygon(
                    box(4.6, 4.6, 15.4, 15.4).exterior,
                    [box(6.6, 6.6, 13.4, 13.4).exterior],
                ),
                Polygon(
                    box(6.9, 6.9, 13.1, 13.1).exterior,
                    [box(8.9, 8.9, 11.1, 11.1).exterior],
                ),
                box(9.2, 9.2, 10.8, 10.8),
            ],
            [5, 1, 4, 2, 3],
            1.0,
            [
                Polygon(box(0, 0, 20, 20).exterior, [box(2, 2, 18, 18).exterior]),
                Polygon(
                    box(2, 2, 18, 18).exterior,
                    [box(4.6, 4.6, 15.4, 15.4).exterior],
                ),
                Polygon(
                    box(4.6, 4.6, 15.4, 15.4).exterior,
                    [box(6.6, 6.6, 13.4, 13.4).exterior],
                ),
                Polygon(
                    box(6.6, 6.6, 13.4, 13.4).exterior,
                    [box(9.2, 9.2, 10.8, 10.8).exterior],
                ),
                box(9.2, 9.2, 10.8, 10.8),
            ],
            id="gaps_between_five_nesting_levels_are_filled",
        ),
        pytest.param(
            [],
            [],
            1.0,
            [],
            id="empty_coverage",
        ),
    ],
)
def test_fill_gaps(
    coverage: list[Polygon],
    priorities: list[int] | None,
    gap_width: float,
    expected: list[Polygon],
) -> None:
    result = fill_gaps(
        coverage_clean(np.array(coverage, dtype=object)),
        None if priorities is None else np.array(priorities),
        gap_width=gap_width,
    )

    assert equals(result, np.array(expected, dtype=object)).all()


@pytest.mark.parametrize(
    ("gap_width", "gap_area", "require_both", "expected_receiver"),
    [
        pytest.param(
            1.0,
            None,
            False,
            Polygon(
                [
                    (0, 1),
                    (1, 1),
                    (1, 1.6),
                    (2.2, 1.6),
                    (2.2, 1),
                    (5.5, 1),
                    (5.5, 5),
                    (0, 5),
                ]
            ),
            id="width_only_merges_narrow_gap",
        ),
        pytest.param(
            None,
            1.5,
            False,
            Polygon(
                [(0, 1), (1, 1), (1, 0.4), (2.2, 0.4), (2.2, 1), (5, 1), (5, 5), (0, 5)]
            ),
            id="area_only_merges_small_gap",
        ),
        pytest.param(
            1.0,
            1.5,
            False,
            Polygon(
                [
                    (0, 1),
                    (1, 1),
                    (1, 0.4),
                    (2.2, 0.4),
                    (2.2, 1),
                    (5.5, 1),
                    (5.5, 5),
                    (0, 5),
                ]
            ),
            id="either_criterion_merges_both_gaps",
        ),
        pytest.param(
            1.0,
            1.5,
            True,
            Polygon(
                [(0, 1), (1, 1), (1, 1.6), (2.2, 1.6), (2.2, 1), (5, 1), (5, 5), (0, 5)]
            ),
            id="require_both_merges_neither_gap",
        ),
    ],
)
def test_fill_gaps_with_area_and_width(
    gap_width: float | None,
    gap_area: float | None,
    require_both: bool,
    expected_receiver: Polygon,
) -> None:
    bottom_polygon = Polygon(
        [(0, 0), (10, 0), (10, 1), (2.2, 1), (2.2, 0.4), (1, 0.4), (1, 1), (0, 1)]
    )
    coverage = coverage_clean(
        np.array(
            [
                Polygon(
                    [
                        (0, 1),
                        (1, 1),
                        (1, 1.6),
                        (2.2, 1.6),
                        (2.2, 1),
                        (5, 1),
                        (5, 5),
                        (0, 5),
                    ]
                ),
                box(5.5, 1, 10, 5),
                bottom_polygon,
                box(0, 5, 10, 6),
            ],
            dtype=object,
        )
    )

    result = fill_gaps(
        coverage,
        np.array([1, 2, 3, 3]),
        gap_width=gap_width,
        gap_area=gap_area,
        require_both=require_both,
    )

    expected = np.array(
        [expected_receiver, box(5.5, 1, 10, 5), bottom_polygon, box(0, 5, 10, 6)],
        dtype=object,
    )
    assert equals(result, expected).all()


def test_fill_gaps_without_criteria_raises() -> None:
    with pytest.raises(
        ValueError, match=re.escape("Either gap_width or gap_area must be given")
    ):
        fill_gaps(np.array([box(0, 0, 1, 1)], dtype=object))


@pytest.mark.parametrize(
    ("geom", "grid_size", "expected"),
    [
        pytest.param(
            Point(7.789, -7.789),
            0.1,
            Point(7.8, -7.8),
            id="decimeters",
        ),
        pytest.param(
            Point(235557.167, 6711231.685, 2.756),
            0.001,
            Point(235557.167, 6711231.685, 2.7560000000000002),
            id="xy_by_scale_z_by_grid_size",
        ),
        pytest.param(
            Point(7.789, 4.4, 5.6),
            1.0000001,
            Point(8.0, 4.0, 6.0000006),
            id="grid_size_near_integer",
        ),
    ],
)
def test_snap_to_grid_postgis_matches_postgis_3_6_rounding(
    geom: BaseGeometry,
    grid_size: float,
    expected: BaseGeometry,
):
    snapped = snap_to_grid(np.array([geom]), grid_size, mode="postgis")

    assert equals_identical(snapped[0], expected)


@pytest.mark.parametrize("mode", ["postgis", "postgis_pre_3_6"])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        pytest.param(
            LineString([(0.0, 0.0, 1.0), (0.0001, 0.0, 2.0), (1.0, 1.0, 3.0)]),
            LineString([(0.0, 0.0, 1.0), (0.0, 0.0, 2.0), (1.0, 1.0, 3.0)]),
            id="line_point_differing_in_z_is_kept",
        ),
        pytest.param(
            LineString([(0.0, 0.0, 1.0), (0.0001, 0.0, 1.0), (1.0, 1.0, 3.0)]),
            LineString([(0.0, 0.0, 1.0), (1.0, 1.0, 3.0)]),
            id="line_point_repeated_in_xyz_is_removed",
        ),
        pytest.param(
            Polygon([(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 0.0001, 2.0)]),
            Polygon([(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 0.0, 2.0)]),
            id="ring_differing_in_z_does_not_collapse",
        ),
    ],
)
def test_snap_to_grid_postgis_repeated_points_compare_z(
    geom: BaseGeometry,
    expected: BaseGeometry,
    mode: Literal["postgis", "postgis_pre_3_6"],
):
    snapped = snap_to_grid(np.array([geom]), 0.001, mode=mode)

    assert equals_identical(snapped[0], expected)
