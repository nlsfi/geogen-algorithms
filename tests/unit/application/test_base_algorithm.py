#  Copyright (c) 2025 National Land Survey of Finland (Maanmittauslaitos)
#
#  This file is part of geogen-algorithms.
#
#  SPDX-License-Identifier: MIT
import re
from typing import ClassVar, Literal

import pytest
from geopandas import GeoDataFrame
from geopandas.testing import assert_geodataframe_equal
from pandas import Index
from pandas.testing import assert_index_equal
from pydantic import Field, ValidationError
from shapely import (
    GeometryCollection,
    LinearRing,
    LineString,
    MultiLineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
    equals_identical,
)

from geogenalg.application import (
    BaseAlgorithm,
    ReferenceDataInformation,
    supports_identity,
)
from geogenalg.core.exceptions import (
    GeometryTypeError,
    InvalidCRSError,
    MissingReferenceError,
)


def test_index_reset_without_identity_support():
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    input_data = GeoDataFrame(
        {
            "a": [1, 2, 3],
            "b": ["x", "y", "z"],
            "geom": [Point(0, 0), Point(1, 1), Point(2, 2)],
        },
        index=["abc", "def", "ghi"],
        geometry="geom",
        crs="EPSG:3857",
    )

    output_data = MockAlg().execute(input_data, {})

    assert len(output_data.index.intersection(["abc", "def", "ghi"])) == 0


def test_index_not_reset_with_identity_support():
    @supports_identity
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    input_data = GeoDataFrame(
        {
            "a": [1, 2, 3],
            "b": ["x", "y", "z"],
            "geom": [Point(0, 0), Point(1, 1), Point(2, 2)],
        },
        index=["abc", "def", "ghi"],
        geometry="geom",
        crs="EPSG:3857",
    )

    output_data = MockAlg().execute(input_data, {})

    assert_index_equal(output_data.index, input_data.index)


def test_input_index_converted_to_strings_for_algorithm_use():
    @supports_identity
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    input_data = GeoDataFrame(
        {
            "a": [1, 2, 3],
            "b": ["x", "y", "z"],
            "geom": [Point(0, 0), Point(1, 1), Point(2, 2)],
        },
        index=[111, 222, 333],
        geometry="geom",
        crs="EPSG:3857",
    )

    output_data = MockAlg().execute(input_data, {})

    assert_index_equal(output_data.index, Index(["111", "222", "333"], dtype="string"))


def test_geometry_column_does_not_change():
    @supports_identity
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data.copy().rename_geometry("other_geom")

    input_data = GeoDataFrame(
        {
            "a": [1, 2, 3],
            "b": ["x", "y", "z"],
            "geom": [Point(0, 0), Point(1, 1), Point(2, 2)],
        },
        index=[111, 222, 333],
        geometry="geom",
        crs="EPSG:3857",
    )

    output_data = MockAlg().execute(input_data, {})

    assert input_data.geometry.name == "geom"
    assert output_data.geometry.name == "geom"


@pytest.mark.parametrize(
    ("input_data"),
    [
        (GeoDataFrame(geometry=[Point(0, 0), LineString()])),
        (GeoDataFrame(geometry=[Point(0, 0), Polygon()])),
        (GeoDataFrame(geometry=[Point(0, 0), GeometryCollection()])),
        (GeoDataFrame(geometry=[Point(0, 0), LinearRing()])),
        (GeoDataFrame(geometry=[Point(0, 0), MultiPolygon()])),
        (GeoDataFrame(geometry=[Point(0, 0), MultiPoint()])),
        (GeoDataFrame(geometry=[Point(0, 0), MultiLineString()])),
    ],
    ids=[
        "linestring",
        "polygon",
        "geometrycollection",
        "linearring",
        "multipolygon",
        "multipoint",
        "multilinestring",
    ],
)
def test_wrong_geometry_type_input_data(input_data: GeoDataFrame):
    @supports_identity
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    with pytest.raises(
        GeometryTypeError,
        match=r"Input data must contain only geometries of following types: Point.",
    ):
        MockAlg().execute(input_data, {})


@pytest.mark.parametrize(
    ("reference_data"),
    [
        (GeoDataFrame(geometry=[Point(0, 0), LineString()])),
        (GeoDataFrame(geometry=[Point(0, 0), Polygon()])),
        (GeoDataFrame(geometry=[Point(0, 0), GeometryCollection()])),
        (GeoDataFrame(geometry=[Point(0, 0), LinearRing()])),
        (GeoDataFrame(geometry=[Point(0, 0), MultiPolygon()])),
        (GeoDataFrame(geometry=[Point(0, 0), MultiPoint()])),
        (GeoDataFrame(geometry=[Point(0, 0), MultiLineString()])),
    ],
    ids=[
        "linestring",
        "polygon",
        "geometrycollection",
        "linearring",
        "multipolygon",
        "multipoint",
        "multilinestring",
    ],
)
def test_wrong_geometry_type_reference_data(reference_data: GeoDataFrame):
    @supports_identity
    class MockAlg(BaseAlgorithm):
        reference_key: str = "ref"

        valid_input_geometry_types: ClassVar = {"Point"}
        reference_data_schema: ClassVar = {
            "reference_key": ReferenceDataInformation(
                required=True,
                valid_geometry_types={"Point"},
            ),
        }

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    with pytest.raises(
        GeometryTypeError,
        match=r'Reference data "ref" must contain only geometries of following types: Point.',
    ):
        MockAlg().execute(
            GeoDataFrame(geometry=[Point()], crs="EPSG:3857"), {"ref": reference_data}
        )


@pytest.mark.parametrize(
    ("input_data", "error_msg"),
    [
        (
            GeoDataFrame(
                geometry=[],
                crs=None,
            ),
            "Input data has no coordinate reference system.",
        ),
        (
            GeoDataFrame(
                geometry=[],
                crs="EPSG:4326",
            ),
            "Algorithm requires projected CRS and data does not have one.",
        ),
    ],
    ids=[
        "no_crs",
        "geographic",
    ],
)
def test_input_invalid_crs(
    input_data: GeoDataFrame,
    error_msg: str,
):
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    with pytest.raises(InvalidCRSError, match=re.escape(error_msg)):
        MockAlg().execute(input_data)


@pytest.mark.parametrize(
    ("reference_data", "error_msg"),
    [
        (
            GeoDataFrame(
                geometry=[],
                crs=None,
            ),
            'Reference data "ref" and input data have different coordinate reference systems: None != EPSG:3857.',
        ),
        (
            GeoDataFrame(
                geometry=[],
                crs="EPSG:3067",
            ),
            'Reference data "ref" and input data have different coordinate reference systems: EPSG:3067 != EPSG:3857.',
        ),
    ],
    ids=[
        "no_crs",
        "different",
    ],
)
def test_reference_invalid_crs(
    reference_data: GeoDataFrame,
    error_msg: str,
):
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}
        reference_key: str = "ref"
        reference_data_schema: ClassVar = {
            "reference_key": ReferenceDataInformation(
                required=True,
                valid_geometry_types={"Point"},
            ),
        }

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    with pytest.raises(InvalidCRSError, match=re.escape(error_msg)):
        MockAlg().execute(
            GeoDataFrame(geometry=[], crs="EPSG:3857"),
            reference_data={"ref": reference_data},
        )


def test_no_projected_crs_required():
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}
        requires_projected_crs = False

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    # Just check that no error is raised, no explicit asserts required

    MockAlg().execute(GeoDataFrame(geometry=[], crs="EPSG:4326"))


def test_subalgorithm_is_frozen():
    @supports_identity
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}

        parameter: int = 0

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    with pytest.raises(ValidationError, match=r"1 validation error for MockAlg"):
        MockAlg().parameter = 5  # ty: ignore[invalid-assignment]


def test_limit_int_value():
    @supports_identity
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}
        parameter: int = Field(1, ge=-100, le=100)

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    assert MockAlg().parameter == 1

    # Check no validation error happens
    MockAlg(parameter=0)
    MockAlg(parameter=100)
    MockAlg(parameter=-100)

    with pytest.raises(ValidationError, match=r"1 validation error for MockAlg"):
        MockAlg(parameter=-1000)
    with pytest.raises(ValidationError, match=r"1 validation error for MockAlg"):
        MockAlg(parameter=1000)


def test_algorithm_raises_on_extra_input():
    @supports_identity
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    with pytest.raises(
        ValidationError,
        match="Extra inputs are not permitted",
    ):
        MockAlg(extra_argument=10)  # ty: ignore[unknown-argument]


def test_algorithm_raises_on_nonexistant_reference_key_member():
    @supports_identity
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}
        reference_data_schema: ClassVar[dict[str, ReferenceDataInformation]] = {
            "reference_key__": ReferenceDataInformation(
                valid_geometry_types={"Point"},
                required=True,
            )
        }

        reference_key: str = "reference"
        requires_projected_crs = False

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    with pytest.raises(
        ValueError,
        match=re.escape(
            "Attribute named 'reference_key__' is defined in reference data schema but not found in algorithm instance."
        ),
    ):
        MockAlg(
            reference_key="not_reference",
        ).execute(GeoDataFrame(geometry=[], crs="EPSG:4326"))


def test_algorithm_raises_on_required_reference_data_keys():
    @supports_identity
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}
        reference_data_schema: ClassVar[dict[str, ReferenceDataInformation]] = {
            "reference_key": ReferenceDataInformation(
                valid_geometry_types={"Point"},
                required=True,
            )
        }

        reference_key: str = "reference"
        requires_projected_crs = False

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    with pytest.raises(
        MissingReferenceError,
        match=re.escape(
            "Algorithm has required reference data key(s): 'reference_key', but no reference data passed."
        ),
    ):
        MockAlg(
            reference_key="not_reference",
        ).execute(
            GeoDataFrame(geometry=[], crs="EPSG:4326"),
            None,
        )

    with pytest.raises(
        MissingReferenceError,
        match=re.escape(
            "Algorithm has required reference data key(s): 'reference_key', but no reference data passed."
        ),
    ):
        MockAlg(
            reference_key="not_reference",
        ).execute(
            GeoDataFrame(geometry=[], crs="EPSG:4326"),
            {},
        )


def test_algorithm_raises_on_unexpected_key():
    @supports_identity
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}
        reference_data_schema: ClassVar[dict[str, ReferenceDataInformation]] = {
            "reference_key": ReferenceDataInformation(
                valid_geometry_types={"Point"},
                required=True,
            )
        }

        reference_key: str = "reference_key"
        requires_projected_crs = False

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    with pytest.raises(
        MissingReferenceError,
        match=re.escape(
            "Reference data has unexpected key 'not_reference'. Expected one of 'reference_key'"
        ),
    ):
        MockAlg().execute(
            GeoDataFrame(geometry=[], crs="EPSG:4326"),
            {"not_reference": GeoDataFrame(geometry=[], crs="EPSG:4326")},
        )


def test_algorithm_raises_on_none_reference_data():
    @supports_identity
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}
        reference_data_schema: ClassVar[dict[str, ReferenceDataInformation]] = {
            "reference_key": ReferenceDataInformation(
                valid_geometry_types={"Point"},
                required=True,
            )
        }

        reference_key: str = "reference_key"
        requires_projected_crs = False

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    with pytest.raises(
        MissingReferenceError,
        match=re.escape(
            "Reference data by key 'reference_key' is None. Expected a GeoDataFrame"
        ),
    ):
        MockAlg().execute(
            GeoDataFrame(geometry=[], crs="EPSG:4326"),
            {"reference_key": None},  # ty: ignore[invalid-argument-type]
        )


def test_algorithm_raises_on_missing_key():
    @supports_identity
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}
        reference_data_schema: ClassVar[dict[str, ReferenceDataInformation]] = {
            "reference_key": ReferenceDataInformation(
                valid_geometry_types={"Point"},
                required=True,
            ),
            "other_ref": ReferenceDataInformation(
                valid_geometry_types={"Point"},
                required=False,
            ),
        }

        reference_key: str = "reference_key"
        other_ref: str = "other_ref"
        requires_projected_crs = False

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    with pytest.raises(
        MissingReferenceError,
        match=re.escape("Reference data contains no mandatory key 'reference_key'."),
    ):
        MockAlg().execute(
            GeoDataFrame(geometry=[], crs="EPSG:4326"),
            {"other_ref": GeoDataFrame(geometry=[], crs="EPSG:4326")},
        )


@pytest.mark.parametrize(
    (
        "mode",
        "input_gdf",
        "expected_gdf",
    ),
    [
        pytest.param(
            "no",
            GeoDataFrame(
                geometry=[
                    Polygon([(0, 0), (4, 2), (0, 2), (2, 0), (0, 0)]),
                    LineString([(0, 0), (2, 2), (0, 2), (2, 0)]),
                ]
            ),
            GeoDataFrame(
                geometry=[
                    Polygon([(0, 0), (4, 2), (0, 2), (2, 0), (0, 0)]),
                    LineString([(0, 0), (2, 2), (0, 2), (2, 0)]),
                ]
            ),
            id="no",
        ),
        pytest.param(
            "keep_largest",
            GeoDataFrame(
                geometry=[
                    Polygon([(0, 0), (4, 2), (0, 2), (2, 0), (0, 0)]),
                    LineString([(0, 0), (1, 0), (1, 1), (0.5, 1), (0.5, -1)]),
                ]
            ),
            GeoDataFrame(
                geometry=[
                    Polygon([(4, 2), (1.3333333333, 0.6666666666), (0, 2), (4, 2)]),
                    LineString([(0.5, 0), (1, 0), (1, 1), (0.5, 1), (0.5, 0)]),
                ]
            ),
            id="keep_largest",
        ),
        pytest.param(
            "explode",
            GeoDataFrame(
                geometry=[
                    Polygon([(0, 0), (4, 2), (0, 2), (2, 0), (0, 0)]),
                    LineString([(0, 0), (2, 2), (0, 2), (2, 0)]),
                ]
            ),
            GeoDataFrame(
                geometry=[
                    Polygon([(2, 0), (0, 0), (1.3333333333, 0.6666666666), (2, 0)]),
                    Polygon([(4, 2), (1.3333333333, 0.6666666666), (0, 2), (4, 2)]),
                    LineString([(0, 0), (1, 1)]),
                    LineString([(1, 1), (2, 2), (0, 2), (1, 1)]),
                    LineString([(1, 1), (2, 0)]),
                ],
                index=[
                    "baa9c5438a68272e92280089f0083d7b4e848a005ab6c8a024b7c02c4a6640de",
                    "3359884654652bab2d07915364b4a8685c9d8a8929ce309333fa93f4c3b2b068",
                    "3056460be2e478b5ba0d2eaeb28677f542abd58ea060e896abf2337a18bc3e90",
                    "b06e7d630b456a6de6e87aaaf88bd06c70116138069295c52d315b06d1f474b1",
                    "7dfb606fc6d8cb19e552522634556078eb4e48447b59d35ab287b1227a35f798",
                ],
            ),
            id="explode",
        ),
    ],
)
def test_repair_result_geometries(
    mode: Literal["no", "keep_largest", "explode"],
    input_gdf: GeoDataFrame,
    expected_gdf: GeoDataFrame,
):
    @supports_identity
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point", "LineString", "Polygon"}
        requires_projected_crs = False

        def _execute(self, data, reference_data):  # noqa: ANN001, ANN202, ARG002
            return data

    input_gdf = input_gdf.set_crs("EPSG:3857")
    expected_gdf = expected_gdf.set_crs("EPSG:3857")
    alg = MockAlg(
        repair_result_geometries=mode,
    )

    with pytest.warns(UserWarning, match="contains invalid geometries"):
        result = alg.execute(input_gdf.set_index(input_gdf.index.astype("string")))

    assert_geodataframe_equal(
        result,
        expected_gdf.set_index(expected_gdf.index.astype("string")),
        check_less_precise=True,
    )


def test_result_coordinate_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}

        def _execute(self, data, reference_data):  # noqa: ARG002, ANN001, ANN202
            return data

    gdf = GeoDataFrame(geometry=[Point(1.234, 5.678, 7.789)], crs="EPSG:3067")

    # No setting
    assert MockAlg().execute(gdf).geometry.iloc[0].x == 1.234
    assert MockAlg().execute(gdf).geometry.iloc[0].y == 5.678
    assert MockAlg().execute(gdf).geometry.iloc[0].z == 7.789

    monkeypatch.setenv("GEOGENALG_RESULT_COORDINATE_PRECISION", "0.1")
    assert MockAlg().execute(gdf).geometry.iloc[0].x == 1.2
    assert MockAlg().execute(gdf).geometry.iloc[0].y == 5.7
    assert MockAlg().execute(gdf).geometry.iloc[0].z == 7.8

    # Test explicit parameter overrides env variable
    assert MockAlg(result_coordinate_precision=1).execute(gdf).geometry.iloc[0].x == 1.0
    assert MockAlg(result_coordinate_precision=1).execute(gdf).geometry.iloc[0].y == 6.0
    assert MockAlg(result_coordinate_precision=1).execute(gdf).geometry.iloc[0].z == 8.0

    monkeypatch.setenv("GEOGENALG_RESULT_COORDINATE_PRECISION", "")
    assert MockAlg().execute(gdf).geometry.iloc[0].x == 1.234
    assert MockAlg().execute(gdf).geometry.iloc[0].y == 5.678
    assert MockAlg().execute(gdf).geometry.iloc[0].z == 7.789


def test_repair_result_geometries_env_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}

        def _execute(self, data, reference_data):  # noqa: ARG002, ANN001, ANN202
            return data

    assert MockAlg().repair_result_geometries == "no"

    monkeypatch.setenv("GEOGENALG_REPAIR_RESULT_GEOMETRIES", " explode ")
    assert MockAlg().repair_result_geometries == "explode"

    # Explicit parameter overrides env variable
    assert (
        MockAlg(repair_result_geometries="keep_largest").repair_result_geometries
        == "keep_largest"
    )

    monkeypatch.setenv("GEOGENALG_REPAIR_RESULT_GEOMETRIES", "")
    assert MockAlg().repair_result_geometries == "no"

    monkeypatch.setenv("GEOGENALG_REPAIR_RESULT_GEOMETRIES", "invalid")
    with pytest.raises(ValueError, match="GEOGENALG_REPAIR_RESULT_GEOMETRIES"):
        MockAlg()


@pytest.mark.parametrize("value", ["invalid", "0.0", "-1.0"])
def test_result_coordinate_precision_raises(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}

        def _execute(self, data, reference_data):  # noqa: ARG002, ANN001, ANN202
            return data

    monkeypatch.setenv("GEOGENALG_RESULT_COORDINATE_PRECISION", value)
    with pytest.raises(ValueError, match="GEOGENALG_RESULT_COORDINATE_PRECISION"):
        MockAlg()


def test_result_coordinate_precision_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Point"}

        def _execute(self, data, reference_data):  # noqa: ARG002, ANN001, ANN202
            return data

    gdf = GeoDataFrame(
        geometry=[Point(0.0005, 0.0025, 0.0045)],
        crs="EPSG:3067",
    )

    # geos is default
    assert MockAlg().result_coordinate_precision_mode == "geos"

    geos_out = MockAlg(result_coordinate_precision=0.001).execute(gdf).geometry
    assert equals_identical(geos_out.iloc[0], Point(0.001, 0.003, 0.005))

    # Environment variable selects "postgis" mode
    monkeypatch.setenv("GEOGENALG_RESULT_COORDINATE_PRECISION_MODE", " postgis ")
    assert MockAlg().result_coordinate_precision_mode == "postgis"

    postgis_out = MockAlg(result_coordinate_precision=0.001).execute(gdf).geometry
    assert equals_identical(postgis_out.iloc[0], Point(0.0, 0.002, 0.004))

    monkeypatch.setenv("GEOGENALG_RESULT_COORDINATE_PRECISION_MODE", "postgis_pre_3_6")
    assert MockAlg().result_coordinate_precision_mode == "postgis_pre_3_6"

    # Explicit parameter overrides env variable
    override_out = (
        MockAlg(
            result_coordinate_precision=0.001,
            result_coordinate_precision_mode="geos",
        )
        .execute(gdf)
        .geometry
    )
    assert equals_identical(override_out.iloc[0], Point(0.001, 0.003, 0.005))

    # Empty env variable defaults to geos
    monkeypatch.setenv("GEOGENALG_RESULT_COORDINATE_PRECISION_MODE", "")
    assert MockAlg().result_coordinate_precision_mode == "geos"

    monkeypatch.setenv("GEOGENALG_RESULT_COORDINATE_PRECISION_MODE", "invalid")
    with pytest.raises(ValueError, match="GEOGENALG_RESULT_COORDINATE_PRECISION_MODE"):
        MockAlg()


@pytest.mark.parametrize("mode", ["postgis", "postgis_pre_3_6", "geos"])
def test_result_coordinate_precision_collapsed_geometries_are_dropped(
    mode: Literal["postgis", "postgis_pre_3_6", "geos"],
) -> None:
    @supports_identity
    class MockAlg(BaseAlgorithm):
        valid_input_geometry_types: ClassVar = {"Polygon"}

        def _execute(self, data, reference_data):  # noqa: ARG002, ANN001, ANN202
            return data

    gdf = GeoDataFrame(
        geometry=[
            Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]),
            Polygon([(5.0, 5.0), (5.0002, 5.0), (5.0002, 5.0002)]),
        ],
        index=Index(["kept", "collapsed"], dtype="string"),
        crs="EPSG:3067",
    )

    result = MockAlg(
        result_coordinate_precision=0.001,
        result_coordinate_precision_mode=mode,
    ).execute(gdf)

    assert result.index.tolist() == ["kept"]
