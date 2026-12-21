#  Copyright (c) 2025 National Land Survey of Finland (Maanmittauslaitos)
#
#  This file is part of geogen-algorithms.
#
#  SPDX-License-Identifier: MIT

import re
from collections.abc import Sequence

import numpy as np
import pytest
from geopandas import GeoDataFrame
from numpy.testing import assert_array_almost_equal, assert_array_equal
from pytest_mock import MockerFixture
from shapely import bounds
from shapely.geometry import Point

from geogenalg.application.generalize_navigation_marks import (
    GeneralizeNavigationMarks,
)

LEFT_CLASS = 1
RIGHT_CLASS = 2
OTHER_CLASS = 3

LOCAL_MINIMUM_PAIR_OVERLAPS = np.array(
    [[[5.0, 10.0, 10.0], [10.0, 10.0, 10.0], [10.0, 10.0, 0.0]]]
)


@pytest.fixture
def algorithm() -> GeneralizeNavigationMarks:
    return GeneralizeNavigationMarks(
        navigation_mark_length=60.0,
        navigation_mark_width=20.0,
        boulder_radius=30.0,
    )


def _points_gdf(
    coords: list[tuple[float, float]], **columns: Sequence[float | None]
) -> GeoDataFrame:
    return GeoDataFrame(
        columns,
        geometry=[Point(x, y) for x, y in coords],
        crs="EPSG:3067",
    )


def _candidate_footprints(
    algorithm: GeneralizeNavigationMarks, coords: np.ndarray, rotations: list[float]
) -> np.ndarray:
    return algorithm._navigation_mark_footprints(
        np.repeat(coords, 3, axis=0), np.tile(rotations, len(coords))
    ).reshape(len(coords), 3)


@pytest.mark.parametrize(
    ("rotation", "expected_bounds"),
    [
        pytest.param(0.0, (-10.0, 0.0, 10.0, 60.0), id="upright"),
        pytest.param(90.0, (0.0, -10.0, 60.0, 10.0), id="pointing_east"),
    ],
)
def test_navigation_mark_footprints_with_rotation_returns_rotated_rectangle(
    algorithm: GeneralizeNavigationMarks,
    rotation: float,
    expected_bounds: tuple[float, float, float, float],
):
    footprints = algorithm._navigation_mark_footprints(
        np.array([[0.0, 0.0]]), np.array([rotation])
    )

    assert_array_almost_equal(bounds(footprints[0]), expected_bounds)


@pytest.mark.parametrize(
    ("set_default_rotations", "other_marks", "expected_bounds"),
    [
        pytest.param(
            False,
            _points_gdf([(0.005, 0.0), (100.0, 0.0)], rotation=[0.0, 90.0]),
            [(100.0, -10.0, 160.0, 10.0)],
            id="same_location_as_input_skipped",
        ),
        pytest.param(
            False,
            _points_gdf([(100.0, 0.0), (200.0, 0.0)], rotation=[None, 0.0]),
            [(190.0, 0.0, 210.0, 60.0)],
            id="missing_rotation_skipped",
        ),
        pytest.param(
            True,
            _points_gdf([(100.0, 0.0)], rotation=[None], **{"class": [RIGHT_CLASS]}),
            [(100.0, -10.0, 160.0, 10.0)],
            id="missing_rotation_set_to_default",
        ),
    ],
)
def test_other_navigation_mark_footprints_with_reference_marks_returns_footprints(
    set_default_rotations: bool,
    other_marks: GeoDataFrame,
    expected_bounds: list[tuple[float, float, float, float]],
):
    algorithm = GeneralizeNavigationMarks(
        set_default_rotations=set_default_rotations,
        class_column="class",
        default_right_rotation_classes=frozenset({RIGHT_CLASS}),
        default_right_rotation_degrees=90.0,
    )

    result = algorithm._other_navigation_mark_footprints(
        {"other_navigation_marks": other_marks}, np.array([[0.0, 0.0]])
    )

    assert_array_almost_equal(bounds(result), expected_bounds)


def test_overlaps_with_reference_data_with_boulder_returns_overlap_per_candidate(
    algorithm: GeneralizeNavigationMarks,
):
    coords = np.array([[0.0, 0.0]])
    candidate_footprints = _candidate_footprints(algorithm, coords, [90.0, -90.0, 0.0])

    result = algorithm._overlaps_with_reference_data(
        candidate_footprints, {"boulder_in_water": _points_gdf([(60.0, 0.0)])}, coords
    )

    assert result[0, 0] > 0
    assert_array_equal(result[0, 1:], [0.0, 0.0])


def test_mark_pair_overlaps_with_distant_mark_returns_only_conflicting_pairs(
    algorithm: GeneralizeNavigationMarks,
):
    coords = np.array([[0.0, 0.0], [70.0, 0.0], [500.0, 0.0]])
    candidate_footprints = _candidate_footprints(algorithm, coords, [90.0, -90.0, 0.0])

    mark_pairs, mark_pair_overlaps = algorithm._mark_pair_overlaps(
        coords, candidate_footprints
    )

    expected_overlaps = np.zeros((1, 3, 3))
    expected_overlaps[0, 0, 1] = 50.0 * 20.0
    assert_array_equal(mark_pairs, [[0, 1]])
    assert_array_almost_equal(mark_pair_overlaps, expected_overlaps)


@pytest.mark.parametrize(
    ("mark_pair_overlaps", "expected_rotations"),
    [
        pytest.param(
            np.array([[[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]),
            [1, 0],
            id="conflict_resolved_by_rotating_one_mark",
        ),
        pytest.param(
            LOCAL_MINIMUM_PAIR_OVERLAPS,
            [0, 0],
            id="stuck_in_local_minimum",
        ),
    ],
)
def test_choose_rotations_locally_with_conflicting_pair_returns_best_local_rotations(
    algorithm: GeneralizeNavigationMarks,
    mark_pair_overlaps: np.ndarray,
    expected_rotations: list[int],
):
    result = algorithm._choose_rotations_locally(
        np.zeros((2, 3)), np.array([[0, 1]]), mark_pair_overlaps
    )

    assert_array_equal(result, expected_rotations)


@pytest.mark.parametrize(
    ("max_group_size", "expected_rotations"),
    [
        pytest.param(14, [2, 2], id="global_minimum_found"),
        pytest.param(1, [0, 0], id="group_above_size_limit_unchanged"),
    ],
)
def test_choose_group_rotations_exactly_with_size_limit_solves_groups_within_limit(
    algorithm: GeneralizeNavigationMarks,
    mocker: MockerFixture,
    max_group_size: int,
    expected_rotations: list[int],
):
    mocker.patch(
        "geogenalg.application.generalize_navigation_marks.MAX_EXHAUSTIVE_GROUP_SIZE",
        max_group_size,
    )

    result = algorithm._choose_group_rotations_exactly(
        np.zeros((2, 3)),
        np.array([[0, 1]]),
        LOCAL_MINIMUM_PAIR_OVERLAPS,
        np.array([0, 0]),
    )

    assert_array_equal(result, expected_rotations)


@pytest.mark.parametrize(
    ("set_default_rotations", "data", "expected_message"),
    [
        pytest.param(
            False,
            _points_gdf([(0.0, 0.0)]),
            "Rotation column `rotation` not found",
            id="missing_rotation_column",
        ),
        pytest.param(
            True,
            _points_gdf([(0.0, 0.0)], rotation=[0.0]),
            "Class column `class` not found",
            id="missing_class_column",
        ),
    ],
)
def test_execute_with_missing_column_raises_key_error(
    set_default_rotations: bool,
    data: GeoDataFrame,
    expected_message: str,
):
    algorithm = GeneralizeNavigationMarks(
        set_default_rotations=set_default_rotations, class_column="class"
    )

    with pytest.raises(KeyError, match=re.escape(expected_message)):
        algorithm.execute(data)


@pytest.mark.parametrize(
    ("data", "reference_data", "expected_rotations"),
    [
        pytest.param(
            _points_gdf(
                [(12.0, 0.0), (0.0, 0.0), (25.0, 0.0)],
                rotation=[None, 10.0, -10.0],
            ),
            {},
            [np.nan, 10.0, 10.0],
            id="converging_marks_one_mirrored_missing_rotation_kept",
        ),
        pytest.param(
            _points_gdf([(0.0, 0.0)], rotation=[10.0]),
            {"boulder_in_water": _points_gdf([(40.0, 40.0)])},
            [-10.0],
            id="rotated_away_from_boulder",
        ),
    ],
)
def test_execute_with_overlaps_rotates_marks_to_avoid_overlaps(
    algorithm: GeneralizeNavigationMarks,
    data: GeoDataFrame,
    reference_data: dict[str, GeoDataFrame],
    expected_rotations: list[float],
):
    result = algorithm.execute(data, reference_data)

    assert_array_equal(result["rotation"], expected_rotations)


def test_execute_with_default_rotations_sets_class_rotations():
    algorithm = GeneralizeNavigationMarks(
        set_default_rotations=True,
        class_column="class",
        default_left_rotation_classes=frozenset({LEFT_CLASS}),
        default_right_rotation_classes=frozenset({RIGHT_CLASS}),
    )
    data = _points_gdf(
        [(0.0, 0.0), (500.0, 0.0), (1000.0, 0.0)],
        rotation=[45.0, 45.0, 45.0],
        **{"class": [LEFT_CLASS, RIGHT_CLASS, OTHER_CLASS]},
    )

    result = algorithm.execute(data)

    assert_array_equal(result["rotation"], [-10.0, 10.0, 0.0])
