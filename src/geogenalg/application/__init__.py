#  Copyright (c) 2025 National Land Survey of Finland (Maanmittauslaitos)
#
#  This file is part of geogen-algorithms.
#
#  SPDX-License-Identifier: MIT

import os
from abc import ABC, abstractmethod
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal, TypeVar, final
from warnings import warn

from geopandas import GeoDataFrame, read_file
from pandas.api.types import is_string_dtype
from pydantic import BaseModel, ConfigDict, Field

from geogenalg.core.exceptions import (
    GeometryTypeError,
    InvalidCRSError,
    MissingReferenceError,
)
from geogenalg.core.geometry import (
    largest_part,
    make_valid_ensure_polygon,
    make_valid_extract_linestrings,
    make_valid_extract_polygons,
    node_non_simple,
    snap_to_grid,
)
from geogenalg.split import explode_and_hash_id
from geogenalg.utility.hash import reset_with_random_hash_index
from geogenalg.utility.validation import (
    ShapelyGeometryTypeString,
    check_gdf_geometry_type,
)

_SUPPORTS_IDENTITY_ATTR = "__supports_identity"

GEOGENALG_REPAIR_RESULT_GEOMETRIES_ENV_VAR = "GEOGENALG_REPAIR_RESULT_GEOMETRIES"
GEOGENALG_RESULT_COORDINATE_PRECISION_ENV_VAR = "GEOGENALG_RESULT_COORDINATE_PRECISION"
GEOGENALG_RESULT_COORDINATE_PRECISION_MODE_ENV_VAR = (
    "GEOGENALG_RESULT_COORDINATE_PRECISION_MODE"
)


def _default_repair_result_geometries() -> Literal["no", "keep_largest", "explode"]:
    value = os.environ.get(GEOGENALG_REPAIR_RESULT_GEOMETRIES_ENV_VAR, "").strip()

    if not value:
        return "no"

    repair_options = ("no", "keep_largest", "explode")

    if value not in repair_options:
        msg = (
            f"Invalid value {value!r} for "
            f"{GEOGENALG_REPAIR_RESULT_GEOMETRIES_ENV_VAR}, "
            f"expected one of {', '.join(repair_options)}."
        )
        raise ValueError(msg)

    return value


def _default_result_coordinate_precision() -> float | None:
    value = os.environ.get(GEOGENALG_RESULT_COORDINATE_PRECISION_ENV_VAR, "").strip()

    if not value:
        return None

    try:
        precision = float(value)
    except ValueError:
        precision = 0.0

    if precision <= 0:
        msg = (
            f"Invalid value {value!r} for "
            f"{GEOGENALG_RESULT_COORDINATE_PRECISION_ENV_VAR}, "
            "value must be > 0.0"
        )
        raise ValueError(msg)

    return precision


def _default_result_coordinate_precision_mode() -> Literal[
    "geos", "postgis", "postgis_pre_3_6"
]:
    value = os.environ.get(
        GEOGENALG_RESULT_COORDINATE_PRECISION_MODE_ENV_VAR, ""
    ).strip()

    if not value or value == "geos":
        return "geos"

    if value == "postgis":
        return "postgis"

    if value == "postgis_pre_3_6":
        return "postgis_pre_3_6"

    msg = (
        f"Invalid value {value!r} for "
        f"{GEOGENALG_RESULT_COORDINATE_PRECISION_MODE_ENV_VAR}, "
        "expected one of geos, postgis, postgis_pre_3_6."
    )
    raise ValueError(msg)


@dataclass(frozen=True)
class ReferenceDataInformation:
    """Struct for defining information about reference data an algorithm accepts."""

    valid_geometry_types: AbstractSet[ShapelyGeometryTypeString]
    required: bool


class BaseAlgorithm(ABC, BaseModel):
    """Abstract base class for all algorithms."""

    repair_result_geometries: Literal["no", "keep_largest", "explode"] = Field(
        default_factory=_default_repair_result_geometries
    )
    """Specify if repairing invalid and non-simple geometries should be attempted."""
    result_coordinate_precision: float | None = Field(
        default_factory=_default_result_coordinate_precision, gt=0
    )
    """If not None, result coordinate is set to this grid size."""
    result_coordinate_precision_mode: Literal["geos", "postgis", "postgis_pre_3_6"] = (
        Field(default_factory=_default_result_coordinate_precision_mode)
    )
    """Rounding mode used when snapping result coordinates to grid."""
    valid_input_geometry_types: ClassVar[AbstractSet[ShapelyGeometryTypeString]] = set()
    """Set of accepted geometry types for input data. If there is a mismatch,
    GeometryTypeError will be raised."""
    reference_data_schema: ClassVar[dict[str, ReferenceDataInformation]] = {}
    """Dictionary telling what kind of reference data algorithm accepts."""
    requires_projected_crs: ClassVar[bool] = True
    """Tells whether algorithm requires a projected coordinate reference
    system. If True, when data with non-projected CRS is passed to execute(),
    InvalidCRSError is raised."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    @final
    def execute(
        self,
        data: GeoDataFrame,
        reference_data: dict[str, GeoDataFrame] | None = None,
    ) -> GeoDataFrame:
        """Execute the algorithm.

        Args:
        ----
            data: Input data to be generalized
            reference_data: Any additional data required in the algorithm

        Returns:
        -------
            A GeoDataFrame containing generalized data

        """
        # Convert non-string indices to allow algorithm implementations
        # to rely on the assumption that input index is some kind of string
        if not is_string_dtype(data.index.dtype):
            data = data.set_index(data.index.astype("string"))

        if reference_data is None:
            reference_data = {}

        self._validate_data(data, reference_data)

        output = self._execute(data=data, reference_data=reference_data)

        # Ensure the output has the same geometry column name as the input data
        if output.geometry.name != data.geometry.name:
            output = output.rename_geometry(data.geometry.name)

        # Ensure the output has the same index name as the input data
        if output.index.name != data.index.name:
            output.index.name = data.index.name

        if self.result_coordinate_precision is not None:
            output.geometry = snap_to_grid(
                output.geometry.to_numpy(),
                self.result_coordinate_precision,
                mode=self.result_coordinate_precision_mode,
            )
            output = output.loc[~output.geometry.is_empty]

        if not output.geometry.is_valid.all() or not output.geometry.is_simple.all():
            warn(
                f"{self.__repr_name__()} algorithm result contains invalid geometries.",
                UserWarning,
                stacklevel=2,
            )

            output = self._repair_result_geometries(output)

        if getattr(self, _SUPPORTS_IDENTITY_ATTR, False):
            return output

        return reset_with_random_hash_index(output)

    @abstractmethod
    def _execute(
        self,
        data: GeoDataFrame,
        reference_data: dict[str, GeoDataFrame],
    ) -> GeoDataFrame:
        """Actual implementation of the algorithm.

        Override this method in subclasses, which is called by the equivalent api
        public wrapper.

        Process the data with possible (read only) reference datas, and return the new
        processed data.

        If the algorithm supports preserving feature identities, the output data
        index is expected to contain valid identity hashes and @supports_identity
        decorator is required to be added on the class.
        """

    def _execute_using_geopackage(
        self,
        input_path: str,
        layer_name: str,
        output_path: str,
    ) -> None:
        if not Path(input_path).resolve().exists():
            raise FileNotFoundError

        data = self.execute(
            data=read_file(input_path, layer=layer_name), reference_data={}
        )

        data.to_file(output_path, layer=layer_name)

    @final
    def _validate_data(
        self,
        data: GeoDataFrame,
        reference_data: dict[str, GeoDataFrame],
    ) -> None:
        """Run a series of checks on input and reference data.

        Running this ensures that algorithm subclasses can assume all data passed
        to it
            1) has only geometries of accepted types
            2) has a coordinate reference system
            3) has a projected coordinate reference system
            4) has the same coordinate reference system

        Raises
        ------
            GeometryTypeError: If input or reference data contains invalid
                geometry types, or valid geometry types are not defined for
                subclass.
            InvalidCRSError: If input or reference data has missing, non-projected
                or differing coordinate reference systems.

        """
        if not self.valid_input_geometry_types:
            msg = "Valid input geometry types not defined."
            raise GeometryTypeError(msg)

        if not check_gdf_geometry_type(data, self.valid_input_geometry_types):
            types = (
                next(iter(self.valid_input_geometry_types))
                if len(self.valid_input_geometry_types) == 1
                else f"{', '.join(sorted(self.valid_input_geometry_types))}"
            )
            msg = (
                f"Input data must contain only geometries of following types: {types}."
            )
            raise GeometryTypeError(msg)

        if data.crs is None:
            msg = "Input data has no coordinate reference system."
            raise InvalidCRSError(msg)

        if self.requires_projected_crs and not data.crs.is_projected:
            msg = "Algorithm requires projected CRS and data does not have one."
            raise InvalidCRSError(msg)

        self._validate_reference_data(reference_data)

        for key, reference in reference_data.items():
            # We've already established that the input data has a CRS and
            # either the algorithm a) does not require a projected CRS or b)
            # does require one and the data has one. Therefore it should be
            # enough to just check that the reference data CRS matches the
            # input data CRS.
            if reference.crs != data.crs:
                msg = (
                    f'Reference data "{key}" and input data have different coordinate '
                    f"reference systems: {reference.crs} != {data.crs}."
                )
                raise InvalidCRSError(msg)

    @final
    def _validate_reference_data(  # noqa: C901
        self,
        reference_data: dict[str, GeoDataFrame],
    ) -> None:
        # Check that algorithm actually has expected reference key parameters.
        # This is mostly relevant in the development phase of algorithms.
        for attr in self.reference_data_schema:
            if not hasattr(self, attr):
                msg = (
                    f"Attribute named '{attr}' is defined in reference"
                    " data schema but not found in algorithm instance."
                )
                raise ValueError(msg)

        expected_keys = [getattr(self, attr) for attr in self.reference_data_schema]
        required_dataset_keys = [
            entry[0]
            for entry in self.reference_data_schema.items()
            if entry[1].required
        ]

        # Quick check first; if passed reference data is empty and algorithm
        # has any required reference data, raise error
        if required_dataset_keys and not reference_data:
            msg = (
                "Algorithm has required reference data key(s): '"
                + ", ".join(required_dataset_keys)
                + "', but no reference data passed."
            )
            raise MissingReferenceError(msg)

        # Ensure that passed reference data has no unexpected keys and that the
        # values are not None.
        for key, value in reference_data.items():
            if key not in expected_keys:
                msg = (
                    f"Reference data has unexpected key '{key}'."
                    f""" Expected one of '{", ".join(expected_keys)}'"""
                )
                raise MissingReferenceError(msg)

            if value is None:
                msg = f"Reference data by key '{key}' is None. Expected a GeoDataFrame."
                raise MissingReferenceError(msg)

        # Now we know that
        # a) passed reference_data is not empty if there are required reference datasets
        # b) it does not contain unexpected keys
        # c) all the values are not None
        for schema_key in self.reference_data_schema:
            ref = self.reference_data_schema[schema_key]
            key = getattr(self, schema_key)

            # Check that required reference dataset actually exists in the
            # passed reference_data
            if ref.required and key not in reference_data:
                msg = f"Reference data contains no mandatory key '{key}'."
                raise MissingReferenceError(msg)

            reference = reference_data.get(key)

            if reference is None:
                continue

            if not check_gdf_geometry_type(
                reference,
                ref.valid_geometry_types,
            ):
                types = (
                    next(iter(ref.valid_geometry_types))
                    if len(ref.valid_geometry_types) == 1
                    else f"{', '.join(sorted(ref.valid_geometry_types))}"
                )
                msg = (
                    f'Reference data "{key}" must contain only '
                    "geometries of following types: "
                    f"{types}."
                )
                raise GeometryTypeError(msg)

    @final
    def _repair_result_geometries(self, data: GeoDataFrame) -> GeoDataFrame:
        if self.repair_result_geometries == "no":
            return data

        is_invalid = ~data.geometry.is_valid
        is_non_simple = ~data.geometry.is_simple

        is_line = data.geometry.geom_type == "LineString"
        is_polygon = data.geometry.geom_type == "Polygon"

        if self.repair_result_geometries == "keep_largest":
            target_lines = (is_invalid | is_non_simple) & is_line
            if target_lines.any():
                data.loc[target_lines, data.geometry.name] = (
                    data.loc[target_lines, data.geometry.name]  # ty: ignore[invalid-argument-type]
                    .apply(make_valid_extract_linestrings)
                    .apply(node_non_simple)
                    .apply(largest_part)  # ty: ignore[invalid-assignment]
                )
            target_polygons = is_invalid & is_polygon
            if target_polygons.any():
                data.loc[target_polygons, data.geometry.name] = data.loc[  # ty: ignore[invalid-argument-type]
                    target_polygons, data.geometry.name
                ].apply(make_valid_ensure_polygon)  # ty: ignore[invalid-assignment]

            return data.loc[~data.geometry.is_empty]

        # explode
        target_lines = (is_invalid | is_non_simple) & is_line
        if target_lines.any():
            data.loc[target_lines, data.geometry.name] = (
                data.loc[target_lines, data.geometry.name]  # ty: ignore[invalid-argument-type]
                .apply(make_valid_extract_linestrings)
                .apply(node_non_simple)  # ty: ignore[invalid-assignment]
            )

        target_polygons = is_invalid & is_polygon
        if target_polygons.any():
            data.loc[target_polygons, data.geometry.name] = data.loc[  # ty: ignore[invalid-argument-type]
                target_polygons, data.geometry.name
            ].apply(make_valid_extract_polygons)  # ty: ignore[invalid-assignment]

        data = data.loc[~data.geometry.is_empty]
        return explode_and_hash_id(data, "basealgorithmgeometryrepair")


_Alg = TypeVar("_Alg", bound=type[BaseAlgorithm])


def supports_identity(algorithm_class: _Alg) -> _Alg:  # noqa: UP047, bump min python version to 3.12 or use 3.11 as ruff target
    """Add identity support for an algorithm.

    Use this decorator for algorithms that are explicitly checked to
    support correct identity hash generation.

    Requirements for identity support are:
    - Result dataframe has its index set to SHA256 hash hex str based on some parts of
      the input and output data which are relevant for the algorithm in question.
    - Hash generation is not input order specific
    - Hash generation includes a component for the algorithm, for example a short
      identifier, to avoid producing same hashes from two different algorithms for
      the same input data.

    An algorithm that processes single features only without any clustering etc. can
    preserve the original indexes and still be configured as supports identity.

    For example a clustering algorithm may base its hash generation on each clusters
    sorted input hashes, and a splitting algorithm may base its hash generation on each
    split output components original input hash and the output geometry.

    Returns:
        Wrapped algorithm class with internal identity support marker added.

    """
    setattr(algorithm_class, _SUPPORTS_IDENTITY_ATTR, True)
    return algorithm_class
