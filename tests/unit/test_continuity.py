#  Copyright (c) 2025 National Land Survey of Finland (Maanmittauslaitos)
#
#  This file is part of geogen-algorithms.
#
#  SPDX-License-Identifier: MIT
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from geopandas import GeoDataFrame
from geopandas.geoseries import GeoSeries
from geopandas.testing import assert_geodataframe_equal
from geopandas.tools import overlay
from networkx.classes.graph import Graph
from pandas import Series
from shapely import box
from shapely.geometry import LineString, MultiLineString, Point
from shapely.geometry.base import BaseGeometry

from geogenalg.continuity import (
    add_contiguous_lines_information,
    check_line_connections,
    check_reference_line_connections,
    connect_lines_to_polygon_centroids,
    connect_nearby_endpoints,
    count_connections,
    detect_dead_ends,
    filter_short_contiguous_lines,
    find_all_endpoints,
    flag_connections,
    flag_connections_to_reference,
    flag_polygon_centerline_connections,
    gdf_to_networkx_graph,
    get_contiguous_lengths,
    get_lines_along_reference_lines,
    get_segments_in_polygon_boundary_but_not_in_lines,
    inspect_dead_end_candidates,
    process_lines_and_reconnect,
    smooth_linestring_connections,
)


@pytest.mark.parametrize(
    ("lines", "expected_results", "force_point_to_2d"),
    [
        (
            [LineString([(0, 0), (1, 1)])],
            [(Point(0, 0), 0, 1), (Point(1, 1), 0, 1)],
            False,
        ),
        (
            [LineString([(0, 0), (1, 1)]), LineString([(1, 1), (2, 2)])],
            [
                (Point(0, 0), 0, 1),
                (Point(1, 1), 0, 2),
                (Point(1, 1), 1, 2),
                (Point(2, 2), 1, 1),
            ],
            False,
        ),
        (
            [MultiLineString([[(0, 0), (0.5, 0.5), (1, 0)], [(1, 0), (2, 0)]])],
            [
                (Point(0, 0), 0, 1),
                (Point(1, 0), 0, 2),
                (Point(1, 0), 0, 2),
                (Point(2, 0), 0, 1),
            ],
            False,
        ),
        (
            [LineString([])],
            [],
            False,
        ),
        (
            [LineString([(0, 0, 0), (1, 1, 5)])],
            [(Point(0, 0, 0), 0, 1), (Point(1, 1, 5), 0, 1)],
            False,
        ),
        (
            [LineString([(0, 0, 0), (1, 1, 5)])],
            [(Point(0, 0), 0, 1), (Point(1, 1), 0, 1)],
            True,
        ),
    ],
    ids=[
        "single_line",
        "shared_endpoint",
        "multi_line",
        "empty_line",
        "3d",
        "force_2d",
    ],
)
def test_find_all_endpoints(
    lines: list,
    expected_results: list,
    force_point_to_2d: bool,
):
    assert (
        find_all_endpoints(
            lines,
            force_point_to_2d=force_point_to_2d,
        )
        == expected_results
    )


@pytest.mark.parametrize(
    ("input_gdf", "gap_threshold", "expected_helper_lines"),
    [
        (
            GeoDataFrame(
                geometry=[LineString([(0, 0), (1, 0)]), LineString([(1.1, 0), (2, 0)])],
                crs="EPSG:3067",
            ),
            0.2,
            [LineString([(1, 0), (1.1, 0)]), LineString([(1.1, 0), (1, 0)])],
        ),
        (
            GeoDataFrame(
                geometry=[LineString([(0, 0), (1, 0)]), LineString([(2, 0), (3, 0)])],
                crs="EPSG:3067",
            ),
            0.5,
            [],
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (1, 0)]),
                    LineString([(1, 0.1), (0, 2)]),
                    LineString([(-0.1, 0.1), (-3, 3)]),
                ],
                crs="EPSG:3067",
            ),
            0.2,
            [
                LineString([(1, 0), (1, 0.1)]),
                LineString([(0, 0), (-0.1, 0.1)]),
                LineString([(1, 0.1), (1, 0)]),
                LineString([(-0.1, 0.1), (0, 0)]),
            ],
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0, 0), (1, 0, 0)]),
                    LineString([(1.1, 0, 0), (2, 0, 0)]),
                ],
                crs="EPSG:3903",
            ),
            0.2,
            [
                LineString([(1, 0, 0), (1.1, 0, 0)]),
                LineString([(1.1, 0, 0), (1, 0, 0)]),
            ],
        ),
    ],
    ids=[
        "within_threshold",
        "outside_threshold",
        "multiple_connections",
        "coordinates_with_height",
    ],
)
def test_connect_nearby_endpoints_when_gap_within_threshold(
    input_gdf: GeoDataFrame,
    gap_threshold: float,
    expected_helper_lines: list[LineString],
):
    result = connect_nearby_endpoints(input_gdf, gap_threshold)
    assert isinstance(result, GeoDataFrame)
    assert len(result) == len(expected_helper_lines)
    for geom in result.geometry:
        assert geom.length <= gap_threshold
        assert geom in expected_helper_lines


@pytest.mark.parametrize(
    (
        "input_gdf",
        "threshold_distance",
        "expected_number_of_connected",
        "expected_number_of_unconnected",
    ),
    [
        (
            GeoDataFrame(
                geometry=[LineString([(0, 0), (1, 0)]), LineString([(1.5, 0), (5, 0)])],
                crs="EPSG:3067",
            ),
            1.0,
            2,
            0,
        ),
        (
            GeoDataFrame(
                geometry=[LineString([(0, 0), (1, 0)]), LineString([(5, 0), (10, 0)])],
                crs="EPSG:3067",
            ),
            2.0,
            0,
            2,
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (1, 0)]),
                    LineString([(2, 0), (5, 0)]),
                    LineString([(0, 2), (0, 5)]),
                ],
                crs="EPSG:3067",
            ),
            1.5,
            2,
            1,
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0, 0), (1, 0, 0)]),
                    LineString([(1.1, 0, 0), (2, 0, 0)]),
                ],
                crs="EPSG:3903",
            ),
            0.2,
            2,
            0,
        ),
    ],
    ids=[
        "within_threshold",
        "outside_threshold",
        "multiple_connections",
        "coordinates_with_height",
    ],
)
def test_check_line_connections(
    input_gdf: GeoDataFrame,
    threshold_distance: float,
    expected_number_of_connected: int,
    expected_number_of_unconnected: int,
):
    result = check_line_connections(input_gdf, threshold_distance)
    assert isinstance(result[0], GeoDataFrame)
    assert isinstance(result[1], GeoDataFrame)
    assert len(result[0].index) == expected_number_of_connected
    assert len(result[1].index) == expected_number_of_unconnected


@pytest.mark.parametrize(
    (
        "input_gdf",
        "threshold_distance",
        "reference_gdfs",
        "expected_number_of_connected",
        "expected_number_of_unconnected",
    ),
    [
        (
            GeoDataFrame(
                geometry=[LineString([(0, 0), (1, 0)])],
                crs="EPSG:3067",
            ),
            0.1,
            [
                GeoDataFrame(
                    geometry=[LineString([(1, 0), (2, 0)])],
                    crs="EPSG:3067",
                )
            ],
            1,
            0,
        ),
        (
            GeoDataFrame(
                geometry=[LineString([(0, 0), (1, 0)])],
                crs="EPSG:3067",
            ),
            2.0,
            [
                GeoDataFrame(
                    geometry=[LineString([(5, 0), (10, 0)])],
                    crs="EPSG:3067",
                )
            ],
            0,
            1,
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0, 0), (1, 0, 0)]),
                    LineString([(2, 0, 0), (3, 0, 0)]),
                ],
                crs="EPSG:3903",
            ),
            0.2,
            [
                GeoDataFrame(
                    geometry=[
                        LineString([(0, 0, 0), (0, 1, 0)]),
                    ],
                    crs="EPSG:3903",
                )
            ],
            1,
            1,
        ),
    ],
    ids=[
        "within_threshold",
        "outside_threshold",
        "coordinates_with_height",
    ],
)
def test_check_reference_line_connections(
    input_gdf: GeoDataFrame,
    threshold_distance: float,
    reference_gdfs: list[GeoDataFrame],
    expected_number_of_connected: int,
    expected_number_of_unconnected: int,
):
    result = check_reference_line_connections(
        input_gdf, threshold_distance, reference_gdfs
    )
    assert isinstance(result[0], GeoDataFrame)
    assert isinstance(result[1], GeoDataFrame)
    assert len(result[0].index) == expected_number_of_connected
    assert len(result[1].index) == expected_number_of_unconnected
    assert "is_connected" in result[0].columns


def test_detect_dead_ends():
    gdf = GeoDataFrame(
        geometry=[
            LineString([(0, 0), (1, 0)]),
            LineString([(1, 0), (2, 0)]),
            LineString([(10, 0), (11, 0)]),
        ],
        crs="EPSG:3067",
    )

    normal, dead_end = detect_dead_ends(gdf, threshold_distance=0.01)

    assert len(normal) == 1
    assert len(dead_end) == 2
    assert "first_intersects" in dead_end.columns
    assert "last_intersects" in dead_end.columns


def test_inspect_dead_end_candidates():
    gdf = GeoDataFrame(
        {
            "first_intersects": [True, False],
            "geometry": [
                LineString([(0, 0), (1, 0)]),
                LineString([(2, 0), (3, 0)]),
            ],
        },
        crs="EPSG:3067",
    )

    reference = GeoDataFrame(
        geometry=[LineString([(1, 0), (2, 0)])],
        crs="EPSG:3067",
    )

    result = inspect_dead_end_candidates(
        gdf,
        threshold_distance=0.1,
        reference_gdfs=[reference],
    )

    assert "dead_end_connects_to_ref_gdf" in result.columns
    assert result["dead_end_connects_to_ref_gdf"].any()


@pytest.mark.parametrize(
    (
        "input_gdf",
        "reference_gdf",
        "detection_distance",
        "length_percentage",
        "drop_column",
        "expected_gdf_along_ref",
        "expected_gdf_independent_of_ref",
    ),
    [
        (
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (1, 0)]),
                    LineString([(3, 0), (5, 0)]),
                ],
            ),
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (10, 0)]),
                ],
            ),
            1.0,
            100.0,
            True,
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (1, 0)]),
                    LineString([(3, 0), (5, 0)]),
                ],
            ),
            GeoDataFrame(geometry=[]),
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (1, 0)]),
                    LineString([(2, 0), (3, 0)]),
                ],
            ),
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (1, 0)]),
                ],
            ),
            1.0,
            100.0,
            True,
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (1, 0)]),
                ],
            ),
            GeoDataFrame(
                index=[1],
                geometry=[
                    LineString([(2, 0), (3, 0)]),
                ],
            ),
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (1, 0)]),
                    LineString([(20, 0), (21, 0)]),  # 50% within reference buffer
                ],
            ),
            GeoDataFrame(
                geometry=[
                    LineString([(0, 1), (1, 1)]),
                    LineString([(22.5, -1), (22.5, 1)]),
                ],
            ),
            2.0,
            75.0,
            True,
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (1, 0)]),
                ],
            ),
            GeoDataFrame(
                index=[1],
                geometry=[
                    LineString([(20, 0), (21, 0)]),
                ],
            ),
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (1, 0)]),
                    LineString([(2, 0), (3, 0)]),
                ],
            ),
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (1, 0)]),
                ],
            ),
            1.0,
            100.0,
            False,
            GeoDataFrame(
                {
                    "along_ref": [True],
                },
                geometry=[
                    LineString([(0, 0), (1, 0)]),
                ],
            ),
            GeoDataFrame(
                {
                    "along_ref": [False],
                },
                index=[1],
                geometry=[
                    LineString([(2, 0), (3, 0)]),
                ],
            ),
        ),
    ],
    ids=[
        "both_inside_buffer",
        "one_inside_buffer",
        "length_percentage",
        "drop_column",
    ],
)
def test_get_lines_along_reference_lines(
    input_gdf: GeoDataFrame,
    reference_gdf: GeoDataFrame,
    detection_distance: float,
    length_percentage: float,
    drop_column: bool,
    expected_gdf_along_ref: GeoDataFrame,
    expected_gdf_independent_of_ref: GeoDataFrame,
):
    along, independent = get_lines_along_reference_lines(
        input_gdf,
        reference_gdf,
        detection_distance,
        drop_column=drop_column,
        length_percentage=length_percentage,
    )

    assert_geodataframe_equal(
        along,
        expected_gdf_along_ref,
        check_like=True,
    )
    assert_geodataframe_equal(
        independent,
        expected_gdf_independent_of_ref,
        check_like=True,
    )


@pytest.mark.parametrize(
    (
        "input_gdf",
        "expected_gdf",
    ),
    [
        (
            GeoDataFrame(
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(5, 1), (5, 10)]),
                ],
            ),
            GeoDataFrame(
                {
                    "_start_connected": [
                        True,
                        True,
                    ],
                    "_end_connected": [
                        False,
                        False,
                    ],
                },
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(5, 1), (5, 10)]),
                ],
            ),
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(0, 10), (5, 10)]),
                ],
            ),
            GeoDataFrame(
                {
                    "_start_connected": [
                        False,
                        False,
                    ],
                    "_end_connected": [
                        False,
                        False,
                    ],
                },
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(0, 10), (5, 10)]),
                ],
            ),
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (1, 0)]),
                    LineString([(0, 1), (1, 1)]),
                    LineString([(0, 0), (0, 1)]),
                ],
            ),
            GeoDataFrame(
                {
                    "_start_connected": [
                        True,
                        True,
                        True,
                    ],
                    "_end_connected": [
                        False,
                        False,
                        True,
                    ],
                },
                geometry=[
                    LineString([(0, 0), (1, 0)]),
                    LineString([(0, 1), (1, 1)]),
                    LineString([(0, 0), (0, 1)]),
                ],
            ),
        ),
    ],
    ids=[
        "connected_at_start",
        "no_connections",
        "both_ends_connected_for_one",
    ],
)
def test_flag_connections(
    input_gdf: GeoDataFrame,
    expected_gdf: GeoDataFrame,
):
    assert_geodataframe_equal(
        flag_connections(input_gdf),
        expected_gdf,
        check_like=True,
    )


@pytest.mark.parametrize(
    (
        "input_gdf",
        "reference_gdf",
        "expected_gdf",
    ),
    [
        (
            GeoDataFrame(
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(7, 0), (7, 1)]),
                ],
            ),
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (10, 0)]),
                ],
            ),
            GeoDataFrame(
                {
                    "_start_connected": [
                        False,
                        True,
                    ],
                    "_end_connected": [
                        True,
                        False,
                    ],
                },
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(7, 0), (7, 1)]),
                ],
            ),
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(5, 1), (5, 2)]),
                ],
            ),
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (10, 0)]),
                ],
            ),
            GeoDataFrame(
                {
                    "_start_connected": [
                        False,
                    ],
                    "_end_connected": [
                        False,
                    ],
                },
                geometry=[
                    LineString([(5, 1), (5, 2)]),
                ],
            ),
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(5, 2), (5, 0)]),
                ],
            ),
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (10, 0)]),
                    LineString([(0, 2), (10, 2)]),
                ],
            ),
            GeoDataFrame(
                {
                    "_start_connected": [
                        True,
                    ],
                    "_end_connected": [
                        True,
                    ],
                },
                geometry=[
                    LineString([(5, 2), (5, 0)]),
                ],
            ),
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(5, 1), (5, 2)]),
                ],
            ),
            GeoDataFrame(geometry=[]),
            GeoDataFrame(
                {
                    "_start_connected": [
                        False,
                    ],
                    "_end_connected": [
                        False,
                    ],
                },
                geometry=[
                    LineString([(5, 1), (5, 2)]),
                ],
            ),
        ),
    ],
    ids=[
        "one connected at start, one at end",
        "no connections",
        "both connected",
        "empty reference",
    ],
)
def test_flag_connections_to_reference(
    input_gdf: GeoDataFrame,
    reference_gdf: GeoDataFrame,
    expected_gdf: GeoDataFrame,
):
    assert_geodataframe_equal(
        flag_connections_to_reference(input_gdf, reference_gdf),
        expected_gdf,
        check_like=True,
    )


@pytest.mark.parametrize(
    (
        "source_lines",
        "reference_polygons",
        "expected",
        "kwargs",
    ),
    [
        (
            GeoDataFrame(geometry=[LineString([[0, 0], [1, 0]])]),
            GeoDataFrame(geometry=[box(1, 0, 2, 1)]),
            GeoDataFrame(geometry=[LineString([[0, 0], [1, 0], [1.5, 0.5]])]),
            {},
        ),
        (
            GeoDataFrame(geometry=[LineString([[0, 0], [1, 0]])]),
            GeoDataFrame(geometry=[box(-1, 0, 0, 1)]),
            GeoDataFrame(geometry=[LineString([[-0.5, 0.5], [0, 0], [1, 0]])]),
            {},
        ),
        (
            GeoDataFrame(geometry=[LineString([[0, 0], [1, 0]])]),
            GeoDataFrame(
                geometry=[
                    box(1, 0, 2, 1),
                    box(-1, 0, 0, 1),
                ]
            ),
            GeoDataFrame(
                geometry=[LineString([[-0.5, 0.5], [0, 0], [1, 0], [1.5, 0.5]])]
            ),
            {},
        ),
        (
            GeoDataFrame(geometry=[LineString([[0.25, 0], [0.75, 0]])]),
            GeoDataFrame(
                geometry=[
                    box(1, 0, 2, 1),
                    box(-1, 0, 0, 1),
                ]
            ),
            GeoDataFrame(geometry=[LineString([[0.25, 0], [0.75, 0]])]),
            {},
        ),
        (
            GeoDataFrame(geometry=[LineString([[0, 0], [1, 0]])]),
            GeoDataFrame(
                geometry=[
                    box(1, 0, 2, 1),
                    box(1, 0, 50, 50),
                ]
            ),
            GeoDataFrame(geometry=[LineString([[0, 0], [1, 0], [1.5, 0.5]])]),
            {},
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[0, 1], [1, 1]]),
                ]
            ),
            GeoDataFrame(geometry=[box(1, 0, 2, 1)]),
            GeoDataFrame(
                geometry=[
                    LineString([[0, 0], [1, 0], [1.5, 0.5]]),
                    LineString([[0, 1], [1, 1], [1.5, 0.5]]),
                ]
            ),
            {},
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([[0.5, 0], [0.5, -1], [0, -1], [0, 0]]),
                ]
            ),
            GeoDataFrame(geometry=[box(0, 0, 1, 1)]),
            GeoDataFrame(
                geometry=[
                    LineString(
                        [[0.5, 0.5], [0.5, 0], [0.5, -1], [0, -1], [0, 0], [0.5, 0.5]]
                    ),
                ]
            ),
            {},
        ),
        (
            GeoDataFrame(geometry=[LineString([[-1, 0.5], [-0.5, 0.5]])]),
            GeoDataFrame(geometry=[box(0, 0, 1, 1)]),
            GeoDataFrame(geometry=[LineString([[-1, 0.5], [-0.5, 0.5]])]),
            {},
        ),
        (
            GeoDataFrame(geometry=[LineString([[-1, 0.5], [-0.5, 0.5]])]),
            GeoDataFrame(geometry=[box(0, 0, 1, 1)]),
            GeoDataFrame(geometry=[LineString([[-1, 0.5], [-0.5, 0.5], [0.5, 0.5]])]),
            {"connection_tolerance": 0.6},
        ),
    ],
    ids=[
        "connect_from_end",
        "connect_from_start",
        "connect_from_both",
        "connect_from_none",
        "line_touches_two_polygons",
        "connect_multiple",
        "both_ends_touch_same_polygon",
        "end_near_polygon_not_connected_by_default",
        "end_within_connection_tolerance_connected",
    ],
)
def test_connect_lines_to_polygon_centroids(
    source_lines: GeoDataFrame,
    reference_polygons: GeoDataFrame,
    expected: GeoDataFrame,
    kwargs: dict,
):
    assert_geodataframe_equal(
        connect_lines_to_polygon_centroids(source_lines, reference_polygons, **kwargs),
        expected,
    )


@pytest.mark.parametrize(
    (
        "input_gdf",
        "reference_gdf",
        "expected_gdf",
        "kwargs",
    ),
    [
        (
            GeoDataFrame(
                {
                    "polygon": GeoSeries(
                        [
                            box(0, 0, 2, 100),
                        ]
                    ),
                },
                geometry=[
                    LineString(
                        [
                            [1, 1],
                            [1, 99],
                        ]
                    ),
                ],
            ),
            GeoDataFrame(
                geometry=[
                    box(0, -1, 2, 0),
                ],
            ),
            GeoDataFrame(
                {
                    "polygon": GeoSeries(
                        [
                            box(0, 0, 2, 100),
                        ]
                    ),
                    "_start_connected": [True],
                    "_end_connected": [False],
                },
                geometry=[
                    LineString(
                        [
                            [1, 1],
                            [1, 99],
                        ]
                    ),
                ],
            ),
            {},
        ),
        (
            GeoDataFrame(
                {
                    "polygon": GeoSeries(
                        [
                            box(0, 0, 2, 100),
                        ]
                    ),
                },
                geometry=[
                    LineString(
                        [
                            [1, 1],
                            [1, 99],
                        ]
                    ),
                ],
            ),
            GeoDataFrame(
                geometry=[
                    box(0, 100, 2, 101),
                ],
            ),
            GeoDataFrame(
                {
                    "polygon": GeoSeries(
                        [
                            box(0, 0, 2, 100),
                        ]
                    ),
                    "_start_connected": [False],
                    "_end_connected": [True],
                },
                geometry=[
                    LineString(
                        [
                            [1, 1],
                            [1, 99],
                        ]
                    ),
                ],
            ),
            {},
        ),
        (
            GeoDataFrame(
                {
                    "polygon": GeoSeries(
                        [
                            box(0, 0, 2, 100),
                        ]
                    ),
                },
                geometry=[
                    LineString(
                        [
                            [1, 1],
                            [1, 99],
                        ]
                    ),
                ],
            ),
            GeoDataFrame(
                geometry=[
                    box(0, -1, 2, 0),
                    box(0, 100, 2, 101),
                ],
            ),
            GeoDataFrame(
                {
                    "polygon": GeoSeries(
                        [
                            box(0, 0, 2, 100),
                        ]
                    ),
                    "_start_connected": [True],
                    "_end_connected": [True],
                },
                geometry=[
                    LineString(
                        [
                            [1, 1],
                            [1, 99],
                        ]
                    ),
                ],
            ),
            {},
        ),
        (
            GeoDataFrame(
                {
                    "polygon": GeoSeries(
                        [
                            box(0, 0, 2, 100),
                        ]
                    ),
                },
                geometry=[
                    LineString(
                        [
                            [1, 1],
                            [1, 99],
                        ]
                    ),
                ],
            ),
            GeoDataFrame(
                geometry=[
                    box(5, -1, 10, 0),
                    box(5, 100, 10, 101),
                ],
            ),
            GeoDataFrame(
                {
                    "polygon": GeoSeries(
                        [
                            box(0, 0, 2, 100),
                        ]
                    ),
                    "_start_connected": [False],
                    "_end_connected": [False],
                },
                geometry=[
                    LineString(
                        [
                            [1, 1],
                            [1, 99],
                        ]
                    ),
                ],
            ),
            {},
        ),
        (
            GeoDataFrame(
                {
                    "polygon": GeoSeries(
                        [
                            box(0, 0, 2, 1000),
                        ]
                    ),
                },
                geometry=[
                    LineString(
                        [
                            [1, 1],
                            [1, 999],
                        ]
                    ),
                ],
            ),
            GeoDataFrame(
                geometry=[
                    box(2, 100, 4, 101),
                ],
            ),
            GeoDataFrame(
                {
                    "polygon": GeoSeries(
                        [
                            box(0, 0, 2, 1000),
                        ]
                    ),
                    "_start_connected": [False],
                    "_end_connected": [False],
                },
                geometry=[
                    LineString(
                        [
                            [1, 1],
                            [1, 999],
                        ]
                    ),
                ],
            ),
            {},
        ),
        (
            GeoDataFrame(
                {"polygon": GeoSeries([box(0, 0, 2, 1000)])},
                geometry=[LineString([[1, 1], [1, 999]])],
            ),
            # Ends 0.01 units short of the polygon
            GeoDataFrame(geometry=[box(0, -10, 2, -0.01)]),
            GeoDataFrame(
                {
                    "polygon": GeoSeries([box(0, 0, 2, 1000)]),
                    "_start_connected": [False],
                    "_end_connected": [False],
                },
                geometry=[LineString([[1, 1], [1, 999]])],
            ),
            {},
        ),
        (
            GeoDataFrame(
                {"polygon": GeoSeries([box(0, 0, 2, 1000)])},
                geometry=[LineString([[1, 1], [1, 999]])],
            ),
            # Ends 0.01 units short of the polygon
            GeoDataFrame(geometry=[box(0, -10, 2, -0.01)]),
            GeoDataFrame(
                {
                    "polygon": GeoSeries([box(0, 0, 2, 1000)]),
                    "_start_connected": [True],
                    "_end_connected": [False],
                },
                geometry=[LineString([[1, 1], [1, 999]])],
            ),
            {"connection_tolerance": 0.1},
        ),
    ],
    ids=[
        "start_connected",
        "end_connected",
        "both_connected",
        "none_connected",
        "polygon_on_side_no_connection",
        "gap_not_connected_without_tolerance",
        "gap_connected_with_tolerance",
    ],
)
def test_flag_polygon_centerline_connections(
    input_gdf: GeoDataFrame,
    reference_gdf: GeoDataFrame,
    expected_gdf: GeoDataFrame,
    kwargs: dict,
):
    assert_geodataframe_equal(
        flag_polygon_centerline_connections(
            input_gdf,
            reference_gdf,
            "polygon",
            **kwargs,
        ),
        expected_gdf,
        check_like=True,
    )


@pytest.mark.parametrize(
    (
        "input_gdf",
        "process_function",
        "reconnect_to",
        "expected_gdf",
        "length_tolerance",
    ),
    [
        (
            GeoDataFrame(
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [2, 0]]),
                    LineString([[2, 0], [3, 0]]),
                ],
            ),
            lambda gdf: gdf.drop(1).copy().reset_index(drop=True),
            GeoDataFrame(
                geometry=[
                    LineString([[-5, 5], [5, 5]]),
                ]
            ),
            GeoDataFrame(
                geometry=[
                    LineString([[0, 0], [1, 0], [1, 5]]),
                    LineString([[2, 5], [2, 0], [3, 0]]),
                ],
            ),
            0.0,
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [2, 0]]),
                    LineString([[2, 0], [3, 0]]),
                ],
            ),
            lambda gdf: overlay(
                gdf, GeoDataFrame(geometry=[box(1.25, -1, 1.75, 1)]), how="difference"
            )
            .explode()
            .reset_index(drop=True),
            GeoDataFrame(
                geometry=[
                    LineString([[-5, 5], [5, 5]]),
                ]
            ),
            GeoDataFrame(
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [1.25, 0], [1.25, 5]]),
                    LineString([[1.75, 5], [1.75, 0], [2, 0]]),
                    LineString([[2, 0], [3, 0]]),
                ],
            ),
            0.0,
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [2, 0]]),
                    LineString([[2, 0], [3, 0]]),
                ],
            ),
            lambda gdf: gdf,
            GeoDataFrame(
                geometry=[
                    LineString([[-5, 5], [5, 5]]),
                ]
            ),
            GeoDataFrame(
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [2, 0]]),
                    LineString([[2, 0], [3, 0]]),
                ],
            ),
            0.0,
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [2, 0]]),
                    LineString([[2, 0], [3, 0]]),
                ],
            ),
            lambda gdf: gdf.drop(1).copy().reset_index(drop=True),
            GeoDataFrame(
                geometry=[
                    LineString([[-5, 5], [5, 5]]),
                ]
            ),
            GeoDataFrame(
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[2, 0], [3, 0]]),
                ],
            ),
            1.0,
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([[0, 0], [2, 2], [0, 2]]),
                    LineString([[0, 2], [0, 3]]),
                ],
            ),
            lambda gdf: gdf.drop(1).copy().reset_index(drop=True),
            GeoDataFrame(
                geometry=[
                    LineString([[1, 0], [1, 3]]),
                ]
            ),
            GeoDataFrame(
                geometry=[
                    LineString([[0, 0], [2, 2], [0, 2]]),
                ],
            ),
            0.0,
        ),
    ],
    ids=[
        "reconnect_two",
        "reconnect_cut_line",
        "no_changes",
        "tolerance",
        "non_simple",
    ],
)
def test_process_lines_and_reconnect(
    input_gdf: GeoDataFrame,
    process_function: Callable[[GeoDataFrame], GeoDataFrame],
    reconnect_to: GeoDataFrame | BaseGeometry,
    expected_gdf: GeoDataFrame,
    length_tolerance: float,
):
    assert_geodataframe_equal(
        process_lines_and_reconnect(
            input_gdf,
            process_function,
            reconnect_to,
            length_tolerance=length_tolerance,
        ),
        expected_gdf,
    )


@pytest.mark.parametrize(
    (
        "input_gdf",
        "reference_network",
        "minimum_length",
        "line_type_column",
        "expected_gdf",
    ),
    [
        (
            GeoDataFrame(  # has_some_dead_ends
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [2, 0]]),
                    LineString([[2, 0], [3, 0]]),
                    LineString([[0, -1], [0, 0], [0, 1]]),
                    LineString([[-1, 1], [1, 1]]),
                ],
            ),
            GeoDataFrame(geometry=[]),
            100.0,
            None,
            GeoDataFrame(
                {
                    "contiguous_dead_end": [
                        True,
                        True,
                        True,
                        True,
                        False,
                    ],
                    "contiguous_disconnected": [
                        False,
                        False,
                        False,
                        False,
                        True,
                    ],
                    "contiguous_length": [
                        3.0,
                        3.0,
                        3.0,
                        2.0,
                        2.0,
                    ],
                },
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [2, 0]]),
                    LineString([[2, 0], [3, 0]]),
                    LineString([[0, -1], [0, 0], [0, 1]]),
                    LineString([[-1, 1], [1, 1]]),
                ],
            ),
        ),
        (
            GeoDataFrame(  # network
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [2, 0]]),
                    LineString([[2, 0], [3, 0]]),
                    LineString([[0, -1], [0, 0], [0, 1]]),
                ],
            ),
            GeoDataFrame(geometry=[LineString([[-1, 1], [1, 1]])]),
            100.0,
            None,
            GeoDataFrame(
                {
                    "contiguous_dead_end": [
                        True,
                        True,
                        True,
                        True,
                    ],
                    "contiguous_disconnected": [
                        False,
                        False,
                        False,
                        False,
                    ],
                    "contiguous_length": [
                        3.0,
                        3.0,
                        3.0,
                        2.0,
                    ],
                },
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [2, 0]]),
                    LineString([[2, 0], [3, 0]]),
                    LineString([[0, -1], [0, 0], [0, 1]]),
                ],
            ),
        ),
        (
            GeoDataFrame(  # disconnected
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [2, 0]]),
                    LineString([[5, 5], [6, 5]]),
                    LineString([[6, 5], [8, 5]]),
                ],
            ),
            GeoDataFrame(geometry=[]),
            100.0,
            None,
            GeoDataFrame(
                {
                    "contiguous_dead_end": [
                        False,
                        False,
                        False,
                        False,
                    ],
                    "contiguous_disconnected": [
                        True,
                        True,
                        True,
                        True,
                    ],
                    "contiguous_length": [
                        2.0,
                        2.0,
                        3.0,
                        3.0,
                    ],
                },
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [2, 0]]),
                    LineString([[5, 5], [6, 5]]),
                    LineString([[6, 5], [8, 5]]),
                ],
            ),
        ),
        (
            GeoDataFrame(  # line_type_column
                {
                    "type": [
                        1,
                        2,
                        3,
                        4,
                    ],
                },
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [2, 0]]),
                    LineString([[5, 5], [6, 5]]),
                    LineString([[6, 5], [8, 5]]),
                ],
            ),
            GeoDataFrame(geometry=[]),
            100.0,
            "type",
            GeoDataFrame(
                {
                    "type": [
                        1,
                        2,
                        3,
                        4,
                    ],
                    "contiguous_dead_end": [
                        True,
                        True,
                        True,
                        True,
                    ],
                    "contiguous_disconnected": [
                        False,
                        False,
                        False,
                        False,
                    ],
                    "contiguous_length": [
                        1.0,
                        1.0,
                        1.0,
                        2.0,
                    ],
                },
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [2, 0]]),
                    LineString([[5, 5], [6, 5]]),
                    LineString([[6, 5], [8, 5]]),
                ],
            ),
        ),
        (
            GeoDataFrame(  # single_line
                {
                    "type": [
                        1,
                    ],
                },
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                ],
            ),
            GeoDataFrame(geometry=[]),
            100.0,
            "type",
            GeoDataFrame(
                {
                    "type": [
                        1,
                    ],
                    "contiguous_dead_end": [
                        False,
                    ],
                    "contiguous_disconnected": [
                        True,
                    ],
                    "contiguous_length": [
                        1.0,
                    ],
                },
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                ],
            ),
        ),
        (
            GeoDataFrame({"type": []}),  # empty_input
            GeoDataFrame(geometry=[]),
            100.0,
            "type",
            GeoDataFrame(
                {
                    "type": [],
                    "contiguous_length": Series(dtype="float"),
                    "contiguous_dead_end": Series(dtype="bool"),
                    "contiguous_disconnected": Series(dtype="bool"),
                }
            ),
        ),
        (
            GeoDataFrame({"type": []}),  # empty_input_non_empty_reference
            GeoDataFrame(
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                ],
            ),
            100.0,
            "type",
            GeoDataFrame(
                {
                    "type": [],
                    "contiguous_length": Series(dtype="float"),
                    "contiguous_dead_end": Series(dtype="bool"),
                    "contiguous_disconnected": Series(dtype="bool"),
                }
            ),
        ),
    ],
    ids=[
        "has_some_dead_ends",
        "network",
        "disconnected",
        "line_type_column",
        "single_line",
        "empty_input",
        "empty_input_non_empty_reference",
    ],
)
def test_add_contiguous_lines_information(
    input_gdf: GeoDataFrame,
    reference_network: GeoDataFrame,
    minimum_length: float,
    line_type_column: str | None,
    expected_gdf: GeoDataFrame,
):
    assert_geodataframe_equal(
        add_contiguous_lines_information(
            input_gdf,
            reference_network,
            line_type_column=line_type_column,
        ),
        expected_gdf,
        check_like=True,
    )


@pytest.mark.parametrize(
    (
        "polygons",
        "lines",
        "expected_gdf",
    ),
    [
        (
            GeoDataFrame(
                geometry=[
                    box(0, 0, 1, 1),
                    box(1, 0, 2, 1),
                ],
                crs="EPSG:3857",
            ),
            GeoDataFrame(
                geometry=[
                    LineString(
                        [
                            [0, 0],
                            [1, 0],
                            [2, 0],
                            [2, 1],
                            [2, 1],
                            [1, 1],
                            [0, 1],
                            [0, 0],
                        ]
                    ),
                ],
                crs="EPSG:3857",
            ),
            GeoDataFrame(
                geometry=[
                    LineString(
                        [
                            [1, 0],
                            [1, 1],
                        ]
                    ),
                ],
                crs="EPSG:3857",
            ),
        ),
        (
            GeoDataFrame(
                geometry=[
                    box(0, 0, 1, 1),
                    box(1, 0, 2, 1),
                ],
                crs="EPSG:3857",
            ),
            GeoDataFrame(
                geometry=[
                    LineString(
                        [
                            [0, 0],
                            [1, 0],
                            [2, 0],
                        ]
                    ),
                    LineString(
                        [
                            [2, 1],
                            [1, 1],
                            [0, 1],
                            [0, 0],
                        ]
                    ),
                ],
                crs="EPSG:3857",
            ),
            GeoDataFrame(
                geometry=[
                    LineString([[1, 0], [1, 1]]),
                    LineString([[2, 0], [2, 1]]),
                ],
                crs="EPSG:3857",
            ),
        ),
        (
            GeoDataFrame(
                geometry=[
                    box(0, 0, 1, 1),
                ],
                crs="EPSG:3857",
            ),
            GeoDataFrame(
                geometry=[
                    LineString(
                        [
                            [0, 0],
                            [1, 0],
                            [1, 1],
                            [0, 1],
                            [0, 0],
                        ]
                    ),
                ],
                crs="EPSG:3857",
            ),
            GeoDataFrame(
                geometry=[],
                crs="EPSG:3857",
            ),
        ),
        (
            GeoDataFrame(geometry=[], crs="EPSG:3857"),
            GeoDataFrame(
                geometry=[
                    LineString(
                        [
                            [0, 0],
                            [1, 0],
                            [1, 1],
                            [0, 1],
                            [0, 0],
                        ]
                    ),
                ],
                crs="EPSG:3857",
            ),
            GeoDataFrame(
                geometry=[],
                crs="EPSG:3857",
            ),
        ),
        (
            GeoDataFrame(
                geometry=[
                    box(0, 0, 1, 1),
                ],
                crs="EPSG:3857",
            ),
            GeoDataFrame(
                geometry=[],
                crs="EPSG:3857",
            ),
            GeoDataFrame(
                geometry=[],
                crs="EPSG:3857",
            ),
        ),
    ],
    ids=[
        "in_the_middle",
        "missing_end",
        "no_segments",
        "empty_polygons",
        "empty_lines",
    ],
)
def test_get_segments_in_polygon_boundary_but_not_in_lines(
    polygons: GeoDataFrame,
    lines: GeoDataFrame,
    expected_gdf: GeoDataFrame,
):
    get_segments_in_polygon_boundary_but_not_in_lines(
        polygons,
        lines,
    )

    assert_geodataframe_equal(
        get_segments_in_polygon_boundary_but_not_in_lines(
            polygons,
            lines,
        ),
        expected_gdf,
    )


@pytest.mark.parametrize(
    (
        "input_gdf",
        "spline_subdivisions",
        "expected_gdf",
    ),
    [
        (
            GeoDataFrame(geometry=[]),
            10,
            GeoDataFrame(geometry=[]),
        ),
        (
            GeoDataFrame(
                {"attribute": ["1", "2"]},
                index=[1, 2],
                geometry=[
                    LineString(
                        [
                            [0, 0],
                            [1.25, 0.25],
                            [1.75, 1],
                            [2.5, 2],
                            [4, 3],
                        ]
                    ),
                    LineString(
                        [
                            [4, 3],
                            [5, 2],
                            [6, 4.25],
                            [5.5, 4.75],
                            [5, 6],
                        ]
                    ),
                ],
            ),
            3,
            GeoDataFrame(
                {"attribute": ["1", "2"]},
                index=[1, 2],
                geometry=[
                    LineString(
                        [
                            [0, 0],
                            [1.25, 0.25],
                            [1.75, 1],
                            [2.5, 2],
                            [3.583974852831078, 2.7226499018873858],
                            [3.7189260289566217, 2.8341817702000847],
                            [3.8629336676214034, 2.9521410789170366],
                            [4, 3],
                        ]
                    ),
                    LineString(
                        [
                            [4, 3],
                            [4.121990780416937, 2.924822660881621],
                            [4.237040254547688, 2.7795449341292544],
                            [4.353553390593274, 2.646446609406726],
                            [5, 2],
                            [6, 4.25],
                            [5.5, 4.75],
                            [5, 6],
                        ]
                    ),
                ],
            ),
        ),
        (
            GeoDataFrame(
                {"attribute": ["1", "2"]},
                index=[1, 1],
                geometry=[
                    LineString(
                        [
                            [0, 0],
                            [1.25, 0.25],
                            [1.75, 1],
                            [2.5, 2],
                            [4, 3],
                        ]
                    ),
                    LineString(
                        [
                            [4, 3],
                            [5, 2],
                            [6, 4.25],
                            [5.5, 4.75],
                            [5, 6],
                        ]
                    ),
                ],
            ),
            3,
            GeoDataFrame(
                {"attribute": ["1", "2"]},
                index=[1, 1],
                geometry=[
                    LineString(
                        [
                            [0, 0],
                            [1.25, 0.25],
                            [1.75, 1],
                            [2.5, 2],
                            [3.583974852831078, 2.7226499018873858],
                            [3.7189260289566217, 2.8341817702000847],
                            [3.8629336676214034, 2.9521410789170366],
                            [4, 3],
                        ]
                    ),
                    LineString(
                        [
                            [4, 3],
                            [4.121990780416937, 2.924822660881621],
                            [4.237040254547688, 2.7795449341292544],
                            [4.353553390593274, 2.646446609406726],
                            [5, 2],
                            [6, 4.25],
                            [5.5, 4.75],
                            [5, 6],
                        ]
                    ),
                ],
            ),
        ),
    ],
    ids=[
        "empty",
        "line_smoothes",
        "line_smoothes_with_duplicate_index",
    ],
)
def test_smooth_linestring_connections(
    input_gdf: GeoDataFrame,
    spline_subdivisions: int,
    expected_gdf: GeoDataFrame,
):
    result = smooth_linestring_connections(
        input_gdf,
        smoothed_distance=0.5,
        spline_subdivisions=spline_subdivisions,
    )
    assert_geodataframe_equal(
        result,
        expected_gdf,
        check_like=True,
        check_less_precise=True,
    )


@pytest.mark.parametrize(
    (
        "input_gdf",
        "expected_gdf",
    ),
    [
        (
            GeoDataFrame(
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(5, 1), (5, 10)]),
                ],
            ),
            GeoDataFrame(
                {
                    "_start_connections": [
                        1,
                        1,
                    ],
                    "_end_connections": [
                        0,
                        0,
                    ],
                },
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(5, 1), (5, 10)]),
                ],
            ),
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(5, 1), (5, 10)]),
                    LineString([(5, 1), (10, 1)]),
                ],
            ),
            GeoDataFrame(
                {
                    "_start_connections": [
                        2,
                        2,
                        2,
                    ],
                    "_end_connections": [
                        0,
                        0,
                        0,
                    ],
                },
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(5, 1), (5, 10)]),
                    LineString([(5, 1), (10, 1)]),
                ],
            ),
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(5, 1), (5, 10)]),
                    LineString([(5, 1), (10, 1)]),
                    LineString([(-5, 1), (5, 1)]),
                ],
            ),
            GeoDataFrame(
                {
                    "_start_connections": [
                        3,
                        3,
                        3,
                        0,
                    ],
                    "_end_connections": [
                        0,
                        0,
                        0,
                        3,
                    ],
                },
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(5, 1), (5, 10)]),
                    LineString([(5, 1), (10, 1)]),
                    LineString([(-5, 1), (5, 1)]),
                ],
            ),
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(5, 2), (5, 10)]),
                ],
            ),
            GeoDataFrame(
                {
                    "_start_connections": [
                        0,
                        0,
                    ],
                    "_end_connections": [
                        0,
                        0,
                    ],
                },
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(5, 2), (5, 10)]),
                ],
            ),
        ),
    ],
    ids=[
        "one_connection",
        "two_connections",
        "mixed_start_and_end",
        "no_connections",
    ],
)
def test_count_connections(
    input_gdf: GeoDataFrame,
    expected_gdf: GeoDataFrame,
):
    assert_geodataframe_equal(
        count_connections(input_gdf),
        expected_gdf,
        check_like=True,
    )


@pytest.mark.parametrize(
    (
        "gdf",
        "extra_data_to_add",
        "expected_edges",
    ),
    [
        (
            GeoDataFrame(geometry=[]),
            None,
            [],
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                ]
            ),
            None,
            [
                (
                    (0.0, 0.0),
                    (1.0, 0.0),
                    {
                        "idx": 0,
                        "geometry": LineString([[0, 0], [1, 0]]),
                        "length": 1.0,
                    },
                )
            ],
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                    LineString([[1, 0], [1, 1]]),
                ]
            ),
            None,
            [
                (
                    (0.0, 0.0),
                    (1.0, 0.0),
                    {
                        "idx": 0,
                        "geometry": LineString([[0, 0], [1, 0]]),
                        "length": 1.0,
                    },
                ),
                (
                    (1.0, 0.0),
                    (1.0, 1.0),
                    {
                        "idx": 1,
                        "geometry": LineString([[1, 0], [1, 1]]),
                        "length": 1.0,
                    },
                ),
            ],
        ),
        (
            GeoDataFrame(
                {
                    "dummy": ["test"],
                },
                geometry=[
                    LineString([[0, 0], [1, 0]]),
                ],
            ),
            "dummy",
            [
                (
                    (0.0, 0.0),
                    (1.0, 0.0),
                    {
                        "idx": 0,
                        "geometry": LineString([[0, 0], [1, 0]]),
                        "dummy": "test",
                        "length": 1.0,
                    },
                ),
            ],
        ),
    ],
    ids=[
        "empty",
        "single_line",
        "multiple_lines",
        "extra_data_to_add",
    ],
)
def test_gdf_to_networkx_graph(
    gdf: GeoDataFrame,
    extra_data_to_add: list[str] | str | None,
    expected_edges: list[
        tuple[
            tuple[float, float],
            tuple[float, float],
            dict[str, Any],
        ]
    ],
):
    graph = gdf_to_networkx_graph(gdf, extra_data_to_add=extra_data_to_add)

    assert isinstance(graph, Graph)
    assert graph.number_of_edges() == len(expected_edges)

    for start, end, expected_data in expected_edges:
        assert graph.has_edge(start, end)

        edge_data = graph[start][end]

        for column in expected_data:
            assert edge_data[column] == expected_data[column]


@pytest.mark.parametrize(
    (
        "input_gdf",
        "precision",
        "expected",
    ),
    [
        (
            GeoDataFrame(
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(5, 1), (5, 10)]),
                ],
            ),
            6,
            np.array([10.0, 10.0]),
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(5, 1), (5, 10)]),
                    LineString([(5, 1), (10, 1)]),
                ],
            ),
            6,
            np.array([1.0, 9.0, 5.0]),
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(5, 1), (5, 10)]),
                    LineString([(5, 1), (10, 1)]),
                    LineString([(-5, 1), (5, 1)]),
                ],
            ),
            6,
            np.array([1.0, 9.0, 5.0, 10.0]),
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(5, 1), (5, 0)]),
                    LineString([(5, 2), (5, 10)]),
                ],
            ),
            6,
            np.array([1.0, 8.0]),
        ),
        (
            GeoDataFrame(
                geometry=[],
            ),
            6,
            np.array([], dtype=float),
        ),
        (
            GeoDataFrame(
                geometry=[
                    LineString([(0, 0), (1.0000001, 0)]),
                    LineString([(1.0000002, 0), (2, 0)]),
                ],
            ),
            None,
            np.array([1.0000001, 0.9999998]),
        ),
    ],
    ids=[
        "continuous_chain",
        "three_way_junction",
        "four_way_junction",
        "disconnected_lines",
        "empty_gdf",
        "precision_disabled",
    ],
)
def test_get_contiguous_lengths(
    input_gdf: GeoDataFrame,
    precision: int | None,
    expected: np.ndarray,
):
    np.testing.assert_allclose(
        get_contiguous_lengths(input_gdf, precision=precision),
        expected,
    )


@pytest.mark.parametrize(
    (
        "lines",
        "threshold",
        "dead_end_exempt",
        "disconnected_exempt",
        "expected",
    ),
    [
        pytest.param(
            [],
            10.0,
            None,
            None,
            [],
            id="empty",
        ),
        pytest.param(
            [LineString([(0, 0), (100, 0)])],
            10.0,
            None,
            None,
            [True],
            id="long_disconnected_line_kept",
        ),
        pytest.param(
            [LineString([(0, 0), (5, 0)])],
            10.0,
            None,
            None,
            [False],
            id="short_disconnected_line_removed",
        ),
        pytest.param(
            [LineString([(0, 0), (10, 0)])],
            10.0,
            None,
            None,
            [True],
            id="length_equal_to_threshold_kept",
        ),
        pytest.param(
            [
                LineString([(0, 0), (50, 0)]),
                LineString([(50, 0), (100, 0)]),
            ],
            60.0,
            None,
            None,
            [True, True],
            id="total_contiguous_line_length_used",
        ),
        pytest.param(
            [
                LineString([(0, 0), (50, 0)]),
                LineString([(50, 0), (100, 0)]),
            ],
            120.0,
            None,
            None,
            [False, False],
            id="short_disconnected_contiguous_line_removed",
        ),
        pytest.param(
            [LineString([(0, 0), (5, 0)])],
            10.0,
            [True],
            None,
            [False],
            id="dead_end_exemption_does_not_protect_disconnected_line",
        ),
        pytest.param(
            [
                LineString([(0, 0), (50, 0)]),
                LineString([(50, 0), (100, 0)]),
            ],
            120.0,
            None,
            [True, False],
            [True, False],
            id="disconnected_exemption_is_per_line",
        ),
        pytest.param(
            [
                LineString([(0, 0), (-100, 0)]),
                LineString([(0, 0), (100, 0)]),
                LineString([(0, 0), (0, 5)]),
            ],
            10.0,
            None,
            None,
            [True, True, False],
            id="short_dead_end_removed",
        ),
        pytest.param(
            [
                LineString([(0, 0), (-100, 0)]),
                LineString([(0, 0), (100, 0)]),
                LineString([(0, 0), (0, 5)]),
            ],
            10.0,
            [False, False, True],
            None,
            [True, True, True],
            id="dead_end_exemption_preserves_short_branch",
        ),
        pytest.param(
            [
                LineString([(0, 0), (-100, 0)]),
                LineString([(0, 0), (100, 0)]),
                LineString([(0, 0), (0, 5)]),
            ],
            10.0,
            None,
            [False, False, True],
            [True, True, False],
            id="disconnected_exemption_does_not_protect_dead_end",
        ),
        pytest.param(
            [
                LineString([(0, 0), (1, 0)]),
                LineString([(1, 0), (0, 1)]),
                LineString([(0, 1), (0, 0)]),
                LineString([(0, 0), (-1, 0)]),
            ],
            4.0,
            None,
            None,
            [False, False, False, False],
            id="tail_removal_exposes_short_disconnected_ring",
        ),
    ],
)
def test_filter_short_contiguous_lines(
    lines: np.ndarray,
    threshold: float,
    dead_end_exempt: list[bool] | None,
    disconnected_exempt: list[bool] | None,
    expected: np.ndarray,
):
    geoms = np.array(lines, dtype=object)

    actual = filter_short_contiguous_lines(
        geoms,
        threshold,
        dead_end_exempt=(
            None if dead_end_exempt is None else np.array(dead_end_exempt, dtype=bool)
        ),
        disconnected_exempt=(
            None
            if disconnected_exempt is None
            else np.array(disconnected_exempt, dtype=bool)
        ),
    )

    np.testing.assert_array_equal(actual, np.array(expected, dtype=bool))
