#  Copyright (c) 2025 National Land Survey of Finland (Maanmittauslaitos)
#
#  This file is part of geogen-algorithms.
#
#  SPDX-License-Identifier: MIT
from __future__ import annotations

from collections.abc import Iterable, Sequence
from copy import deepcopy
from enum import Enum
from itertools import chain, pairwise
from statistics import mean
from typing import (
    TYPE_CHECKING,
    Literal,
    NamedTuple,
    TypeAlias,
    cast,
    overload,
)
from warnings import warn

import numpy as np
from geopandas import GeoDataFrame, GeoSeries
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.spatial import Delaunay, KDTree
from shapely import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
    STRtree,
    area,
    boundary,
    contains_xy,
    count_coordinates,
    coverage_union_all,
    crosses,
    difference,
    force_2d,
    force_3d,
    get_coordinates,
    get_exterior_ring,
    get_num_coordinates,
    get_parts,
    get_point,
    get_rings,
    get_segments,
    get_type_id,
    get_x,
    get_z,
    has_z,
    is_closed,
    is_empty,
    is_missing,
    is_simple,
    is_valid,
    length,
    line_interpolate_point,
    line_merge,
    linestrings,
    make_valid,
    minimum_width,
    multilinestrings,
    multipolygons,
    node,
    normalize,
    point_on_surface,
    points,
    polygonize,
    polygons,
    remove_repeated_points,
    segmentize,
    set_coordinates,
    set_precision,
    shortest_line,
    simplify,
    union_all,
    within,
)
from shapely.affinity import scale, translate
from shapely.geometry import LinearRing
from shapely.geometry.base import BaseGeometry, BaseMultipartGeometry
from shapely.ops import linemerge, nearest_points, split
from shapelysmooth import catmull_rom_smooth
from simplification.cutil import simplify_coords_vw_idx

from geogenalg.core.exceptions import (
    GeometryOperationError,
    GeometryTypeError,
    InvalidGeometryError,
)
from geogenalg.core.graph import filter_short_chains, label_chains
from geogenalg.core.parallel import (
    in_parallel,
    query_tree,
    union_all_by_group,
    union_all_by_row,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from shapely.coords import CoordinateSequence

PointLike: TypeAlias = Point | tuple[float, ...]  # noqa: UP040
SkipCoordsInput: TypeAlias = MultiPoint | Iterable[PointLike] | None  # noqa: UP040


def substring(
    line: LineString,
    start_distance: float,
    end_distance: float,
) -> LineString:
    """Extract a portion of a LineString between two distances.

    Args:
    ----
        line: LineString to extract from.
        start_distance: Distance to start extraction from.
        end_distance: Distance to end extraction at.

    Returns:
    -------
        Extracted LineString.

    """
    coords = get_coordinates(line, include_z=line.has_z)

    segment_vectors = np.diff(coords[:, :2], axis=0)
    segment_lengths = np.linalg.norm(segment_vectors, axis=1)
    cumulative_distances = np.insert(np.cumsum(segment_lengths), 0, 0.0)

    line_length = cumulative_distances[-1]
    start_distance = max(0.0, min(start_distance, line_length))
    end_distance = max(0.0, min(end_distance, line_length))

    if start_distance > end_distance:
        start_distance, end_distance = end_distance, start_distance

    mask = (cumulative_distances > start_distance) & (
        cumulative_distances < end_distance
    )
    coords_in_middle = coords[mask]

    start_coord = get_coordinates(
        line_interpolate_point(line, start_distance), include_z=line.has_z
    )
    end_coord = get_coordinates(
        line_interpolate_point(line, end_distance), include_z=line.has_z
    )

    return LineString(np.vstack((start_coord, coords_in_middle, end_coord)))


class LineExtendFrom(Enum):
    """An enumeration describing from which end a linestring should be extended."""

    END = -1
    START = 0
    BOTH = 1
    NONE = None

    @classmethod
    def from_bools(cls, *, extend_start: bool, extend_end: bool) -> LineExtendFrom:
        """Construct enum from boolean values.

        Returns
        -------
            Enum object constructed from given values.

        """
        if extend_start and extend_end:
            return LineExtendFrom.BOTH
        if extend_start:
            return LineExtendFrom.START
        if extend_end:
            return LineExtendFrom.END
        return LineExtendFrom.NONE


class Dimensions(NamedTuple):
    """Simple named tuple describing the dimensions of a rectangle."""

    width: float
    height: float


@overload
def ensure_geoms(geom: Point) -> list[Point]: ...
@overload
def ensure_geoms(geom: MultiPoint) -> list[Point]: ...
@overload
def ensure_geoms(geom: LineString) -> list[LineString]: ...
@overload
def ensure_geoms(geom: MultiLineString) -> list[LineString]: ...
@overload
def ensure_geoms(geom: Polygon) -> list[Polygon]: ...
@overload
def ensure_geoms(geom: MultiPolygon) -> list[Polygon]: ...


def ensure_geoms(geom: BaseGeometry) -> Sequence[BaseGeometry]:
    """Return list of geometry parts, even for single geometries.

    This is a convenience function to allow f.e. iterating over geometry parts
    without explicitly checking if the input is a single or multigeometry.

    Returns:
    -------
        All geometries in a list.

    Note:
    ----
        Output is a Python list, not a GeometrySequence.

        If https://github.com/shapely/shapely/pull/1965 gets merged, this
        is subject for removal.

    """
    if isinstance(geom, BaseMultipartGeometry):
        return list(geom.geoms)

    return [geom]


@overload
def _modify_geometry_and_handle_multigeometries(
    geom: Polygon,
    func: Callable[[Polygon], Polygon],
) -> Polygon: ...
@overload
def _modify_geometry_and_handle_multigeometries(
    geom: MultiPolygon,
    func: Callable[[Polygon], Polygon],
) -> MultiPolygon: ...
@overload
def _modify_geometry_and_handle_multigeometries(
    geom: Point,
    func: Callable[[Point], Point],
) -> Point: ...
@overload
def _modify_geometry_and_handle_multigeometries(
    geom: MultiPoint,
    func: Callable[[Point], Point],
) -> MultiPoint: ...
@overload
def _modify_geometry_and_handle_multigeometries(
    geom: MultiLineString,
    func: Callable[[LineString], LineString],
) -> MultiLineString: ...
@overload
def _modify_geometry_and_handle_multigeometries(
    geom: LineString,
    func: Callable[[LineString], LineString],
) -> LineString: ...


def _modify_geometry_and_handle_multigeometries(
    geom: BaseGeometry,
    func: Callable[..., BaseGeometry],
) -> BaseGeometry:
    if isinstance(geom, GeometryCollection):
        msg = "Not implemented for GeometryCollection"
        raise NotImplementedError(msg)

    if isinstance(geom, BaseMultipartGeometry):
        geom = cast("MultiPolygon | MultiPoint | MultiLineString", geom)
        constructor = cast(
            "Callable[[list[BaseGeometry]], BaseGeometry]",
            type(geom),
        )
        return constructor([func(part) for part in geom.geoms])

    geom = cast("Polygon | Point | LineString", geom)
    constructor = cast("Callable[[BaseGeometry], BaseGeometry]", type(geom))
    return constructor(
        func(geom),
    )


def _normalize_skip_coords(
    skip_coords: SkipCoordsInput,
) -> set[tuple[float, ...]]:
    if not skip_coords:
        return set()

    if isinstance(skip_coords, MultiPoint):
        coordinates = get_coordinates(
            skip_coords,
            include_z=bool(skip_coords.has_z),
        )
        return set(map(tuple, coordinates.tolist()))

    normalized = set()
    for item in skip_coords:
        if isinstance(item, Point):
            normalized.add(tuple(item.coords[0]))
        else:
            normalized.add(tuple(item))

    return normalized


def _chaikin_conditional_pass(
    coords: np.ndarray,
    skip_set: set[tuple[float, ...]],
    distance_threshold: float | None,
    *,
    is_linestring: bool,
) -> np.ndarray:
    """Perform a single iteration of the Chaikin corner cutting algorithm.

    Potential conditions can be specified i.e. leaving specific vertices or
    segments which are too long untouched.

    Returns
    -------
        Smoothed coordinates.

    """
    if len(coords) < 2:  # noqa: PLR2004
        return coords

    segment_start_points = coords[:-1]
    segment_end_points = coords[1:]

    # Create interpolated cut coordinates
    q = 0.75 * segment_start_points + 0.25 * segment_end_points
    r = 0.25 * segment_start_points + 0.75 * segment_end_points

    n = len(segment_start_points)

    # First mark all vertices as a no-skip
    skip_vertex_mask = np.zeros(len(coords), dtype=bool)

    if skip_set:
        skip_mask = np.fromiter(
            map(skip_set.__contains__, map(tuple, coords.tolist())),
            dtype=bool,
            count=len(coords),
        )
        skip_vertex_mask |= skip_mask

    if distance_threshold is not None:
        # Measure distance from unsmoothed vertex to the cut points
        cut_distances = 0.25 * np.linalg.norm(
            segment_end_points - segment_start_points,
            axis=1,
        )
        exceeds_threshold = cut_distances > distance_threshold

        skip_vertex_mask[:-1] |= exceeds_threshold
        skip_vertex_mask[1:] |= exceeds_threshold

    # Ensure start and end of closed rings share identical skip status
    if not is_linestring and (skip_vertex_mask[0] or skip_vertex_mask[-1]):
        skip_vertex_mask[0] = True
        skip_vertex_mask[-1] = True

    skip_segment_start_points = skip_vertex_mask[:-1]
    skip_segment_end_points = skip_vertex_mask[1:]

    first_segment_vertices = np.where(
        skip_segment_start_points[:, None],
        segment_start_points,
        q,
    )

    # Create space for double the points and interleave smoothed points.
    # Q (or original start) coordinates in the even indexes
    # R in the odd indices.
    combined = np.empty((2 * n, coords.shape[1]), dtype=coords.dtype)
    combined[0::2] = first_segment_vertices
    combined[1::2] = r

    # Create mask to finally filter out skipped R coordinates
    mask = np.empty(2 * n, dtype=bool)
    mask[0::2] = True
    mask[1::2] = ~skip_segment_end_points

    smoothed_vertices = combined[mask]

    if is_linestring:
        return np.vstack([coords[0:1], smoothed_vertices, coords[-1:]])

    return np.vstack([smoothed_vertices, smoothed_vertices[0:1]])


@overload
def chaikin_smooth_conditional(
    geom: LineString | Polygon,
    *,
    skip_coords: SkipCoordsInput = None,
    iterations: int = 1,
    distance_threshold: float | None = None,
) -> LineString | Polygon: ...
@overload
def chaikin_smooth_conditional(
    geom: GeoSeries,
    *,
    skip_coords: SkipCoordsInput = None,
    iterations: int = 1,
    distance_threshold: float | None = None,
) -> GeoSeries: ...
@overload
def chaikin_smooth_conditional(
    geom: np.ndarray,
    *,
    skip_coords: SkipCoordsInput = None,
    iterations: int = 1,
    distance_threshold: float | None = None,
) -> np.ndarray: ...


def chaikin_smooth_conditional(
    geom: LineString | Polygon | GeoSeries | np.ndarray,
    *,
    skip_coords: SkipCoordsInput = None,
    iterations: int = 1,
    distance_threshold: float | None = None,
) -> LineString | Polygon | GeoSeries | np.ndarray:
    """Smooth input geometry or geometries.

    This is an implementation of Chaikin's corner cutting line smoothing
    algorithm, with the addition of being able to skip the smoothing of
    specific points and points where smoothing would create segments
    which are too long.

    Args:
    ----
        geom: Geometry or geometries to smooth.
        skip_coords: List of points to skip. If a corresponding coordinate exists
            in the input geometry, it is guaranteed to remain unchanged.
        iterations: Number of iterations i.e. smoothing passes. Each pass
            doubles the number of vertices (minus the skipped coordinates) i.e.
            increase with caution, growth is exponential.
        distance_threshold: Maximum distance from an unsmoothed vertex to
            a potential cut vertex. If exceeded, segment will not be smoothed.

    Returns:
    -------
        Smoothed geometry or geometries.

    Note:
    ----
        If skipping of coordinates is not required, prefer shapelysmooth's
        function as it is likely to be more efficient.

    Raises:
    ------
        TypeError: If passed geometry is not a LineString or a Polygon.


    """
    if iterations <= 0:
        return geom

    skip_set = _normalize_skip_coords(skip_coords)

    if isinstance(geom, GeoSeries):
        return geom.apply(
            lambda single: _chaikin_smooth_geometry(
                single,
                skip_set,
                iterations,
                distance_threshold,
            ),
        )  # ty: ignore[no-matching-overload]

    if isinstance(geom, np.ndarray):
        smoothed = np.empty(len(geom), dtype=object)
        smoothed[:] = [
            _chaikin_smooth_geometry(single, skip_set, iterations, distance_threshold)
            for single in geom
        ]
        return smoothed

    return _chaikin_smooth_geometry(geom, skip_set, iterations, distance_threshold)


def _chaikin_smooth_geometry(
    geom: LineString | Polygon,
    skip_set: set[tuple[float, ...]],
    iterations: int,
    distance_threshold: float | None,
) -> LineString | Polygon:
    if isinstance(geom, LineString):
        coords = np.asarray(geom.coords, dtype=np.float64)
        for _ in range(iterations):
            coords = _chaikin_conditional_pass(
                coords,
                skip_set,
                distance_threshold,
                is_linestring=True,
            )
        return LineString(coords)

    if isinstance(geom, Polygon):
        exterior_coords = np.asarray(geom.exterior.coords, dtype=np.float64)
        interior_coords_list = [
            np.asarray(interior.coords, dtype=np.float64) for interior in geom.interiors
        ]

        for _ in range(iterations):
            exterior_coords = _chaikin_conditional_pass(
                exterior_coords,
                skip_set,
                distance_threshold,
                is_linestring=False,
            )

            interior_coords_list = [
                _chaikin_conditional_pass(
                    coords,
                    skip_set,
                    distance_threshold,
                    is_linestring=False,
                )
                for coords in interior_coords_list
            ]

        return Polygon(exterior_coords, interior_coords_list)

    msg = f"Expected LineString or Polygon, got '{type(geom)}'"
    raise TypeError(msg)


def perforate_polygons_with_gdf_exteriors(
    geoms: GeoSeries,
    gdf: GeoDataFrame,
) -> GeoSeries:
    """Add the exteriors of a polygon GeoDataFrame as holes to polygons.

    The purpose of this function over a simple difference operation is to
    handle cases where there are polygon(s) inside interior rings of the input
    geometry and you need to add holes only for the exteriors. This is useful
    f.e. for recursive islands and lakes. With difference, the result would be
    a multipolygon with all the contained geometries as parts.

    Args:
    ----
        geoms: Polygons to which holes will be added
        gdf: A GeoDataFrame whose geometry exteriors will be added as holes

    Returns:
    -------
        The new polygons with the holes added.

    """
    exteriors = np.asarray(
        polygons(get_exterior_ring(gdf.geometry.to_numpy())),
        dtype=object,
    )

    # Only the exteriors fully inside a geometry become holes in it
    holes = union_by_predicate(geoms, exteriors, "contains")

    has_holes = ~is_empty(holes)
    result = geoms.to_numpy().copy()
    result[has_holes] = difference(result[has_holes], holes[has_holes])

    return GeoSeries(result, index=geoms.index, crs=geoms.crs)


def extract_interior_rings(geometry: Polygon | MultiPolygon) -> MultiPolygon:
    """Extract interior rings (holes) of a geometry as a new geometry.

    Returns
    -------
        Interior rings as a MultiPolygon.

    """
    if isinstance(geometry, Polygon):
        polygons = [Polygon(interior) for interior in geometry.interiors]
    else:
        polygons = []
        for geom in geometry.geoms:
            for interior in geom.interiors:
                polygons.append(Polygon(interior))

    return MultiPolygon(polygons)


def mean_z(geom: BaseGeometry, nodata_value: float = -999.999) -> float:
    """Calculate the mean of z values in a geometry's vertices.

    Returns
    -------
        The calculated mean.

    Raises
    ------
        GeometryTypeError: If geometry is a collection or does not have z values.

    """
    if not geom.has_z:
        msg = "Geometry does not include z coordinate!"
        raise GeometryTypeError(msg)

    if geom.geom_type == "GeometryCollection":
        msg = "mean z calculation not implemented for GeometryCollection"
        raise GeometryTypeError(msg)

    # shapely.get_coordinates doesn't work with polygons in this use case, since
    # it also returns the bounding vertex for each ring in the polygon, which
    # can skew the results especially if there are multiple interior rings.
    if "Polygon" not in geom.geom_type:
        z_values = [
            float(coords[2])
            for coords in get_coordinates(geom, include_z=True)
            if coords[2] != nodata_value
        ]
    else:
        # Turn polygon into to a (Multi)LineString and drop the last vertex(es).
        boundary = geom.boundary

        if boundary.geom_type == "LineString":
            return mean_z(LineString(boundary.coords[:-1]))

        return mean_z(
            MultiLineString([LineString(line.coords[:-1]) for line in boundary.geoms])
        )

    return mean(z_values)


def oriented_envelope_dimensions(geom: Polygon) -> Dimensions:
    """Calculate the dimensions of a geometry from its oriented envelope.

    Returns
    -------
        The width and height of the oriented envelope.

    Raises
    ------
        InvalidGeometryError: If input polygon is invalid.

    """
    if not geom.is_valid:
        msg = "Rectangle not valid"
        raise InvalidGeometryError(msg)

    envelope = cast("Polygon", geom.oriented_envelope)

    x, y = envelope.exterior.coords.xy

    point_1 = Point(x[0], y[0])
    point_2 = Point(x[1], y[1])
    point_3 = Point(x[2], y[2])

    lengths = (point_1.distance(point_2), point_2.distance(point_3))

    return Dimensions(width=min(lengths), height=max(lengths))


def elongation(polygon: Polygon) -> float:
    """Calculate the elongation of a polygon.

    Returns
    -------
        The ratio of the height (longest side) to the width (shorter side)
        of its minimum bounding oriented envelope.

    """
    dimensions = oriented_envelope_dimensions(polygon)
    return dimensions.width / dimensions.height


def extract_interior_rings_gdf(areas: GeoDataFrame) -> GeoDataFrame:
    """Extract the interior rings of a polygon geodataframe.

    Returns
    -------
        A new geodataframe containing the interior rings.

    Raises
    ------
        GeometryTypeError: If geometries are not polygons or multipolygons.

    """
    if not all(
        geom_type in {"Polygon", "MultiPolygon"}
        for geom_type in areas.geometry.geom_type.to_numpy()
    ):
        msg = """Cannot extract interior rings from
        a geodataframe with non-polygon geometries"""
        raise GeometryTypeError(msg)

    interiors = areas

    # interiors are given as a list of LinearRings, polygonize
    interiors.geometry = interiors.geometry.interiors.apply(polygonize)  # ty: ignore[no-matching-overload]

    # polygonize gives a GeometryCollection, filter out empty ones
    interiors = interiors.loc[~interiors.geometry.is_empty]

    # explode GeometryCollection to individual features
    return interiors.explode()


def explode_line(line: LineString | MultiLineString) -> MultiLineString:
    """Explode a line geometry to all its constituent segments.

    Returns
    -------
        MultiLineString where each segment is its own part.

    """
    # TODO: switch to using shapely.get_segments() once we have shapely >=2.2.0

    def _linestring_to_segments(line: LineString) -> list[LineString]:
        return [
            LineString((a, b))
            for a, b in zip(line.coords, line.coords[1:], strict=False)
        ]

    if isinstance(line, LineString):
        return MultiLineString(_linestring_to_segments(line))

    lines = []
    for linestring in line.geoms:
        lines += _linestring_to_segments(linestring)

    return MultiLineString(lines)


def lines_to_segments(lines: GeoSeries) -> GeoSeries:
    """Convert lines to segments.

    Returns
    -------
        A GeoSeries of line geometries containing all line segments
        from the input GeoSeries.

    Raises
    ------
        GeometryTypeError: if param `lines` contains other geometry
        types than lines.

    """
    if not all(geom_type == "LineString" for geom_type in lines.geom_type.to_numpy()):
        msg = "All geometries must be LineStrings."
        raise GeometryTypeError(msg)

    return GeoSeries(
        [segment for line in lines for segment in explode_line(line).geoms],
        crs=lines.crs,
    )


def scale_line_to_length(
    geom: LineString,
    length: float,
) -> LineString:
    """Scale line to given length.

    Returns
    -------
        A version of the input geometry which has been scaled to the
        given length.

    Raises
    ------
        ValueError: If param `geom` has no length.
        ValueError: If param `length` is less than or equal to 0.

    """
    if geom.length <= 0:
        msg = "Geometry has no length"
        raise ValueError(msg)

    if length <= 0:
        msg = "Length must be above zero"
        raise ValueError(msg)

    scaling_factor = length / geom.length

    if scaling_factor == 1:
        return LineString(geom)

    return scale(geom, xfact=scaling_factor, yfact=scaling_factor)  # noqa: SC200


def move_to_point(geom: BaseGeometry, point: Point) -> BaseGeometry:
    """Move geometry to given point position.

    Returns
    -------
        A version of the input geometry which has been moved to the
        given point position.

    """
    dx = point.x - geom.centroid.x
    dy = point.y - geom.centroid.y

    return translate(geom, xoff=dx, yoff=dy)  # noqa: SC200


def extend_line_to_nearest(
    line: LineString,
    extend_to: BaseGeometry,
    extend_from: LineExtendFrom,
    length_tolerance: float = 0.0,
) -> LineString:
    """Extend line to nearest point.

    If line forms a ring (starts and ends at same point) it is returned
    unchanged, as extending it would cause a self-intersection. If extended
    segment's length is under length_tolerance it will not be added.

    Args:
    ----
        line: Input line to extend.
        extend_to: Geometry to extend to.
        extend_from: From which end the line should extend from (or both).
        length_tolerance: Minimum distance for extended part.

    Returns:
    -------
        A version of the input line which has been extended to the
        nearest point of another geometry. The extension can be done from
        the end or start of the line, or alternatively both ends.

    Raises:
    ------
        GeometryOperationError: If merge operation fails to produce LineString.

    """
    # TODO: BEFORE RELEASE: remove in favor of extend_lineS_to_nearest?
    if extend_from == LineExtendFrom.NONE:
        return line

    start = Point(line.coords[0])
    end = Point(line.coords[-1])

    if start == end:  # line forms a ring, can't extend without self-intersection
        return line

    match extend_from:
        case LineExtendFrom.BOTH:
            points = [
                start,
                end,
            ]
        case LineExtendFrom.START:
            points = [
                start,
            ]
        case LineExtendFrom.END:
            points = [
                end,
            ]

    new_segments = []

    for point in points:
        new_segment = shortest_line(point, extend_to)

        if (
            length_tolerance > 0.0 and new_segment.length > length_tolerance
        ) or new_segment.crosses(line):
            continue

        new_segments.append(new_segment)

    new_segments.append(line)

    merged = linemerge(new_segments)

    if isinstance(merged, MultiLineString):
        msg = f"Merge result was not a LineString: {merged}"
        raise GeometryOperationError(msg)

    return merged


def point_on_line(
    line: LineString,
    distance: float,
) -> Point:
    """Get point along line.

    Returns
    -------
        A point which is the given distance away and collinear to either
        the first or last segment of the input line. If distance is > 0 the point
        is calculated from the last segment and if < 0 the first segment.

    Raises
    ------
        ValueError: If line does not have exactly 2 vertices.

    """
    required_coords = 2

    if len(line.coords) != required_coords:
        msg = "Line must only have two vertices"
        raise ValueError(msg)

    if distance == 0:
        return Point(line.coords[-1])

    from_start = distance < 0

    if from_start:
        start_x = line.coords[0][0]
        start_y = line.coords[0][1]

        end_x = line.coords[1][0]
        end_y = line.coords[1][1]
    else:
        start_x = line.coords[1][0]
        start_y = line.coords[1][1]

        end_x = line.coords[0][0]
        end_y = line.coords[0][1]

    t = abs(distance) / line.length
    t *= -1

    px = ((1 - t) * start_x) + (t * end_x)
    py = ((1 - t) * start_y) + (t * end_y)

    return Point(px, py)


def extend_line_by(
    line: LineString,
    extend_by: float,
    extend_from: LineExtendFrom,
) -> LineString:
    """Extend line by given distance.

    Returns
    -------
        Version of the input line which has been extended by the given distance
        either from its start or end segment, or both.

    Raises
    ------
        ValueError: if extend_from is less or equal than 0
        GeometryOperationError: if line has no length.

    """
    if extend_by <= 0:
        msg = "Extension distance must be above zero."
        raise ValueError(msg)

    if line.length == 0.0:
        msg = "Can't extend line with no length."
        raise GeometryOperationError(msg)

    first_segment = LineString((line.coords[0], line.coords[1]))
    last_segment = LineString((line.coords[-2], line.coords[-1]))

    if extend_from == LineExtendFrom.END:
        point = point_on_line(last_segment, extend_by)

        return insert_vertex(line, point, len(line.coords) + 1)

    if extend_from == LineExtendFrom.START:
        point = point_on_line(first_segment, -extend_by)

        return insert_vertex(line, point, 0)

    point_1 = point_on_line(first_segment, -extend_by)
    point_2 = point_on_line(last_segment, extend_by)

    new_line = insert_vertex(line, point_1, 0)
    return insert_vertex(new_line, point_2, len(line.coords) + 1)


def assign_nearest_z(
    source_gdf: GeoDataFrame,
    target_gdf: GeoDataFrame,
    *,
    overwrite_z: bool = False,
) -> GeoDataFrame:
    """Copy nearest Z values from source to target geometries.

    Attaches Z values to all geometries in `target_gdf` by
    finding nearest vertex in the source geometries and using
    its Z value. Uses KDTree from SciPy to perform the lookup.

    Works for Polygon, LineString, and Point geometries and their
    multi versions.

    Replaces any NaN Z coordinate in `target_gdf` with a nearest
    value even if `overwrite_z` is False.

    Args:
    ----
        source_gdf: GeoDataFrame with Z values.
        target_gdf: GeoDataFrame without Z values to upgrade.
        overwrite_z: Whether to overwrite possible Z values in
            target_gdf geometries.

    Returns:
    -------
        A copy of `target_gdf` with Z values or the input `target_gdf`
        if no Z values where found in `source_gdf`.

    """
    if source_gdf.empty or target_gdf.empty:
        return target_gdf

    source_geoms = source_gdf.geometry.values
    source_mask = (
        has_z(source_geoms) & ~is_empty(source_geoms) & ~is_missing(source_geoms)
    )
    if not np.any(source_mask):
        return target_gdf

    source_coords = get_coordinates(source_geoms[source_mask], include_z=True)

    valid_z_mask = ~np.isnan(source_coords[:, 2])
    if not np.any(valid_z_mask):
        return target_gdf

    clean_source = source_coords[valid_z_mask]

    tree = KDTree(clean_source[:, :2])
    source_z = clean_source[:, 2]

    target_geoms = target_gdf.geometry.to_numpy()
    valid_geom_mask = ~is_empty(target_geoms) & ~is_missing(target_geoms)

    if not np.any(valid_geom_mask):
        return target_gdf

    geoms_to_update = force_3d(target_geoms[valid_geom_mask])
    target_coords = get_coordinates(geoms_to_update, include_z=True)

    if overwrite_z:
        missing_z_mask = np.ones(len(target_coords), dtype=bool)
    else:
        original_coords = get_coordinates(target_geoms[valid_geom_mask], include_z=True)
        missing_z_mask = np.isnan(original_coords[:, 2])

    if np.any(missing_z_mask):
        # TODO: instead of workers=-1 use thread manager num_workers() once it's added?
        _, idx = tree.query(target_coords[missing_z_mask, :2], workers=-1)
        target_coords[missing_z_mask, 2] = source_z[idx]

        set_coordinates(geoms_to_update, target_coords)

    updated_geoms = target_geoms.copy()
    updated_geoms[valid_geom_mask] = geoms_to_update

    result_gdf = target_gdf.copy()
    result_gdf.geometry = updated_geoms

    return result_gdf


def assign_z_from_attribute(
    gdf: GeoDataFrame,
    z_attribute: str,
    *,
    overwrite_z: bool = False,
    replace_nan: float = -1,
) -> GeoDataFrame:
    """Assign Z values to geometries from a GeoDataFrame attribute.

    Sets the Z value of all vertices in each geometry to the value
    of the specified attribute for that row. Works for Point, LineString,
    and Polygon geometries and their multi versions.

    Args:
    ----
        gdf: GeoDataFrame with geometries and a Z attribute column.
        z_attribute: Name of the column to use as Z value.
        overwrite_z: Whether to overwrite existing Z values.
        replace_nan: Any NaN/null Z values in the column will be replaced with
            this.

    Returns:
    -------
        A copy of `gdf` with Z values assigned from the attribute.

    """
    if gdf.empty:
        return gdf.copy()

    result_gdf = gdf.copy()
    geoms = result_gdf.geometry.to_numpy()
    z = result_gdf[z_attribute].fillna(replace_nan).to_numpy()

    if overwrite_z:
        geoms = force_2d(geoms)

    result_gdf.geometry = force_3d(geoms, z=z)
    return result_gdf


def largest_part(
    geom: BaseGeometry,
    *,
    size_function: Callable[[BaseGeometry], float] | None = None,
) -> BaseGeometry:
    """Get largest part of multipart geometry.

    Does not work for MultiPoints. By default size is determined by
    length for MultiLineStrings, and area for MultiPolygons.

    If input geometry is not a multigeometry, it is returned unchanged.

    Args:
    ----
        geom: Multipart geometry.
        size_function: Optionally set different function for calculating
            size of geometry.

    Returns:
    -------
        Largest part as a single geometry.

    Raises:
    ------
        TypeError: If input geometry is a (Multi)Point.
        NotImplementedError: if input geometry is a GeometryCollection.

    """
    if isinstance(geom, MultiPoint | Point):
        msg = "Can't reduce (Multi)Point to largest."
        raise TypeError(msg)

    if isinstance(geom, GeometryCollection):
        msg = "Not implemented for geometry collection."
        raise NotImplementedError(msg)

    if not isinstance(geom, MultiPolygon | MultiLineString):
        return geom

    if size_function is None:
        size_function = length if isinstance(geom, MultiLineString) else area

    return max(geom.geoms, key=size_function)


def remove_small_parts(
    geom: BaseGeometry,
    threshold: float,
    *,
    size_function: Callable[[BaseGeometry], float] | None = None,
) -> MultiLineString | MultiPolygon | LineString | Polygon:
    """Remove small parts of a geometry.

    By default size is determined by length for (Multi)LineStrings,
    and area for (Multi)Polygons.

    If input is a single geometry and its size is under the threshold,
    an empty geometry is returned.

    Args:
    ----
        geom: Geometry to process.
        threshold: Size threshold.
        size_function: Optionally set different function for calculating
            size of geometry.

    Returns:
    -------
        Processed geometry with small parts removed.

    Raises:
    ------
        TypeError: If input geometry is a MultiPoint.
        NotImplementedError: If input geometry is a GeometryCollection.

    """
    if isinstance(geom, Point | MultiPoint):
        msg = "Can't remove small parts from point geometry."
        raise TypeError(msg)

    # TODO: implement for geometrycollection
    if isinstance(geom, GeometryCollection):
        msg = "Not implemented for GeometryCollection"
        raise NotImplementedError(msg)

    if size_function is None:
        size_function = (
            length if isinstance(geom, LineString | MultiLineString) else area
        )

    geometry_type = type(geom)

    if isinstance(geom, BaseMultipartGeometry):
        parts = [part for part in geom.geoms if size_function(part) > threshold]

        geometry_type = cast("type[MultiPolygon | MultiLineString]", geometry_type)

        if parts:
            return geometry_type(parts)

        return geometry_type()

    if size_function(geom) > threshold:
        return cast("Polygon | LineString", geom)

    geometry_type = cast("type[Polygon | LineString]", geometry_type)
    return geometry_type()


def centerline_length(
    geom: Polygon,
    *,
    exterior_only: bool = False,
) -> float:
    """Calculate length of polygon's centerline.

    Args:
    ----
        geom: Polygon geometry.
        exterior_only: Calculate length from polygon's exterior ring only.

    Returns:
    -------
        Length of centerline. If centerline cannot be formed correctly (such as
        for empty polygons), returns 0.0.

    """
    line = centerline(
        Polygon(geom.exterior) if exterior_only else geom, simplify_tolerance=0.5
    )

    if not isinstance(line, MultiLineString | LineString):
        return 0.0

    return line.length


def remove_line_segments_at_wide_sections(
    line: LineString | MultiLineString,
    mask: Polygon | MultiPolygon,
    threshold: float,
) -> LineString | MultiLineString:
    """Remove line segments at wide section of mask polygon.

    Segments are removed from line where approximate width of mask polygon at the
    segment's centroid is under the threshold.

    This function is intended to work with a polygons' centerline.

    Args:
    ----
        line: Line to process.
        mask: Polygon to check width from.
        threshold: Width threshold.

    Returns:
    -------
        Remaining segments, as merged line(s).

    """
    segments = get_segments(get_parts(line))

    # Check width at each segment and keep only segments which are under the
    # width threshold.
    ends = get_coordinates(segments).reshape(-1, 2, 2)
    midpoints = ends.mean(axis=1)

    directions = ends[:, 1] - ends[:, 0]

    perpendicular_directions = np.column_stack((-directions[:, 1], directions[:, 0]))
    perpendicular_directions *= (
        threshold / 2 / np.hypot(*perpendicular_directions.T)[:, np.newaxis]
    )

    perpendicular_segments = linestrings(
        np.stack(
            (
                midpoints - perpendicular_directions,
                midpoints + perpendicular_directions,
            ),
            axis=1,
        )
    )

    remaining_segments = segments[~within(perpendicular_segments, mask)]

    result = linemerge(list(remaining_segments))
    # Despite its return annotation, linemerge might return an empty GeometryCollection.
    # Make sure this function always returns what is annotated.
    if isinstance(result, GeometryCollection) and result.is_empty:
        return MultiLineString()

    return result


def segment_bearing(segment: LineString) -> float:
    """Calculate the direction of a two-point LineString relative to north.

    Calculation is done in the Cartesian plane.

    The input geometry must be a segment, i.e. a LineString consisting
    of two vertexes.

    Returns:
    -------
        The calculated direction in degrees.

    Raises:
    ------
        GeometryOperationError: If geometry does not have exactly two vertexes,
            or has two identical vertexes.

    Note:
    ----
        If you want to compare the direction of two segments you may want to
        normalize them first, because although segments may appear similarly
        oriented, they may have differently ordered vertexes, resulting in a
        significantly different result.

    """
    if count_coordinates(segment) != 2:  # noqa: PLR2004
        msg = "Input geometry must have two vertexes."
        raise GeometryOperationError(msg)

    dx = segment.coords[0][0] - segment.coords[1][0]
    dy = segment.coords[0][1] - segment.coords[1][1]

    if dx == 0 and dy == 0:
        msg = "Segment has duplicate vertexes."
        raise GeometryOperationError(msg)

    m = np.sqrt(dx**2 + dy**2)
    direction = np.atan2(dx / m, dy / m)

    if direction < 0:
        return np.degrees(direction + 2 * np.pi)

    return np.degrees(direction)


def segment_direction(
    segment: LineString,
    *,
    unit: Literal["degrees", "radians"] = "degrees",
) -> float:
    """Calculate the direction of a two-point LineString.

    Calculation is done in the Cartesian plane. The direction is normalized
    so that segments with reversed vertex order have the same direction.

    The input geometry must be a segment, i.e. a LineString consisting
    of two vertices.

    Returns
    -------
        The calculated direction in the given unit. The value is normalized
        to [0, 180) degrees or [0, π) radians.

    Raises
    ------
        GeometryOperationError: If geometry does not have exactly two vertices,
            or has two identical vertices.

    """
    if count_coordinates(segment) != 2:  # noqa: PLR2004
        msg = "Input geometry must have two vertices."
        raise GeometryOperationError(msg)

    vertex_1 = segment.coords[0]
    vertex_2 = segment.coords[1]

    if vertex_1 == vertex_2:
        msg = "Segment has duplicate vertices."
        raise GeometryOperationError(msg)

    angle = np.atan2(vertex_2[1] - vertex_1[1], vertex_2[0] - vertex_1[0])

    if unit == "degrees":
        return np.degrees(angle) % 180

    return angle % np.pi


def equalize_z(  # noqa: C901, PLR0911
    geom: BaseGeometry,
    *,
    method: Literal["min", "max"],
) -> BaseGeometry:
    """Set same z value for each vertex in geometry.

    Args:
    ----
        geom: Geometry to process.
        method: How z value is determined.

    Returns:
    -------
        Processed geometry.

    """
    if not geom.has_z:
        return geom

    z_values = np.array([coord[2] for coord in get_coordinates(geom, include_z=True)])

    z_to_set = float(z_values.min() if method == "min" else z_values.max())

    def _z_for_coord_seq(
        coords: CoordinateSequence,
    ) -> list[tuple[float, float, float]]:
        return [(coord[0], coord[1], z_to_set) for coord in coords]

    def _make_point(coords: CoordinateSequence) -> Point:
        return Point(coords[0][0], coords[0][1], z_to_set)

    def _make_polygon(poly: Polygon) -> Polygon:
        exterior_with_z = _z_for_coord_seq(poly.exterior.coords)
        interiors_with_z = [_z_for_coord_seq(ring.coords) for ring in poly.interiors]
        return Polygon(shell=exterior_with_z, holes=interiors_with_z)

    if geom.geom_type == "Point":
        return _make_point(geom.coords)
    if geom.geom_type == "MultiPoint":
        return MultiPoint(
            [_make_point(geom.coords) for geom in cast("MultiPoint", geom).geoms]
        )
    if geom.geom_type == "LineString":
        return LineString(_z_for_coord_seq(geom.coords))
    if geom.geom_type == "LinearRing":
        return LinearRing(_z_for_coord_seq(geom.coords))
    if geom.geom_type == "MultiLineString":
        return MultiLineString(
            [
                LineString(
                    _z_for_coord_seq(geom.coords),
                )
                for geom in cast("MultiLineString", geom).geoms
            ]
        )
    if geom.geom_type == "Polygon":
        return _make_polygon(cast("Polygon", geom))
    if geom.geom_type == "MultiPolygon":
        return MultiPolygon(
            [_make_polygon(polygon) for polygon in cast("MultiPolygon", geom).geoms]
        )

    msg = f"Function not implemented for geom type: {geom.geom_type}"
    raise NotImplementedError(msg)


def polygon_rings_to_multilinestring(
    polygon: Polygon | MultiPolygon,
) -> MultiLineString:
    """Get all rings of (Multi)Polygon as a MultiLineString.

    Returns
    -------
        Rings as MultiLineString.

    """

    def _get_rings(single_polygon: Polygon) -> list[LinearRing]:
        return [
            single_polygon.exterior,
            *list(single_polygon.interiors),
        ]

    if isinstance(polygon, Polygon):
        return MultiLineString(_get_rings(polygon))

    return MultiLineString(
        list(chain.from_iterable(_get_rings(poly) for poly in polygon.geoms)),
    )


def split_linear_geometry(  # noqa: C901
    in_geom: LineString | LinearRing,
    split_with: BaseGeometry,
) -> MultiLineString:
    """Split linestring or linear ring.

    The purpose of using this function over shapely.ops.split() is that it handles
    a behavior where when splitting a closed linear geometry an extra part
    is produced. For other cases prefer shapely's function.

    Returns
    -------
        Processed geometry, always as a MultiLineString (even if no splitting
        occurred).

    Raises
    ------
        NotImplementedError: If split_with is a GeometryCollection.
        GeometryOperationError: If geometry couldn't be split as expected.

    """
    geom = in_geom
    if isinstance(in_geom, LinearRing):
        geom = LineString(in_geom)

    if geom.is_empty or split_with.is_empty or not split_with.intersects(geom):
        return MultiLineString([geom])

    if not geom.is_ring:
        return MultiLineString(
            [cast("LineString", part) for part in split(geom, split_with).geoms]
        )

    modified_split_with = split_with

    # If we're splitting with a (Multi)Polygon, use only its exterior and
    # interior rings as lines, otherwise we'll remove whole sections of the
    # input line, not split it.
    if isinstance(split_with, Polygon | MultiPolygon):
        modified_split_with = polygon_rings_to_multilinestring(split_with)
    elif isinstance(split_with, GeometryCollection):
        msg = "Split linear geometry with GeometryCollection not implemented."
        raise NotImplementedError(msg)

    splits_at = geom.intersection(modified_split_with)

    # We can't really split a ring by just one point, and if we go ahead with a
    # difference operation it gives an unwanted result with an extra part, so
    # just return geometry unchanged.
    if isinstance(splits_at, Point):
        return MultiLineString([geom])

    if not isinstance(splits_at, MultiPoint):
        # This should never happen, but if it does let it be known explicitly.
        msg = f"Got unexpected geometry type from intersection: {splits_at.geom_type}."
        raise GeometryOperationError(msg)

    if len(splits_at.geoms) < 2:  # noqa: PLR2004
        return MultiLineString([geom])

    diff = geom.difference(modified_split_with)

    if not isinstance(diff, MultiLineString):
        msg = f"Got unexpected geometry type from difference: {diff.geom_type}."
        raise GeometryOperationError(msg)

    # Extra part does not occur always, if geom is split to a correct number of
    # parts already, return early
    if len(diff.geoms) == len(splits_at.geoms):
        return diff

    # At this point we have a situation where there is an extra part added
    # from the difference, as the first geometry in a MultiLineString.
    # Fix by merging it with the last part.
    parts_to_merge = [diff.geoms[0], diff.geoms[-1]]
    parts = [
        cast("LineString", linemerge(parts_to_merge)),
        *list(diff.geoms)[1:-1],
    ]

    if len(splits_at.geoms) != len(parts):
        msg = "Got unexpected amount of parts in split operation."
        raise GeometryOperationError(msg)

    return MultiLineString(parts)


def ramer_douglas_peucker_simplify_keep_coords(
    geom: LineString,
    tolerance: float,
    keep_coords: set[Point],
) -> LineString:
    """Simplify linestring.

    This is an implementation of the Ramer-Douglas-Peucker algorithm which
    performs simplification of linear geometries. As an addition this
    implementation allows to specify coordinates which will always be kept no
    matter what.

    Args:
    ----
        geom: Geometry to smooth.
        tolerance: Distance parameter used in algorithm, higher value will result
            in more vertices being removed.
        keep_coords: Set of points to keep. If a corresponding coordinate exists
            in the input geometry, it is guaranteed to remain unchanged. If the set
            is empty, shapely's simplify function is used instead.

    Returns:
    -------
        Smoothed geometry.

    Note:
    ----
        If keeping of coordinates is not required, prefer shapely's simplify
        function as it uses the same algorithm and is faster.

    """
    if not keep_coords:
        return cast("LineString", geom.simplify(tolerance))

    CoordList = list[tuple[float, float]] | list[tuple[float, ...]]  # noqa: N806

    def rdp(coords: CoordList) -> CoordList:
        furthest_distance = 0.0
        furthest_point_index = -1

        if len(coords) < 3:  # noqa: PLR2004
            return coords

        start_point = Point(coords[0])
        end_point = Point(coords[-1])

        for i in range(1, len(coords) - 1):
            current_point = Point(coords[i])
            if current_point in keep_coords:
                furthest_distance = tolerance + 1
                furthest_point_index = i
                break

            distance = current_point.distance(LineString([start_point, end_point]))

            if distance > furthest_distance:
                furthest_distance = distance
                furthest_point_index = i

        if furthest_distance > tolerance:
            line_1 = rdp(coords[0 : furthest_point_index + 1])
            line_2 = rdp(coords[furthest_point_index:])

            return line_1[:-1] + line_2

        return [
            start_point.coords[0],
            end_point.coords[0],
        ]

    coords = rdp(list(geom.coords))

    return LineString(coords)


def insert_vertex(
    geom: LineString | LinearRing,
    vertex: Point | tuple[float, ...],
    index: int,
) -> LineString:
    """Insert vertex to a linear geometry at given index.

    If `geom` has z values but the vertex does not, the z coordinate for the
    added vertex will default to 0.0.

    Args:
    ----
        geom: Geometry to add the vertex to.
        vertex: The vertex to add.
        index: The index at which to insert the vertex. Must be a valid index.

    Returns:
    -------
        Geometry with added vertex.

    """
    coords = list(geom.coords)

    def _interpolate_z() -> float:
        if index <= 0:
            return coords[0][2]

        if index >= len(coords):
            return coords[len(coords) - 1][2]

        return (coords[index - 1][2] + coords[index][2]) / 2

    vertex_as_tuple = vertex.coords[0] if isinstance(vertex, Point) else vertex

    index_to_insert = index if index >= 0 else len(coords) - (abs(index) - 1)

    vertex_has_z = len(vertex_as_tuple) == 3  # noqa: PLR2004
    if geom.has_z:
        z = vertex_as_tuple[2] if vertex_has_z else _interpolate_z()

        coords.insert(index_to_insert, (vertex_as_tuple[0], vertex_as_tuple[1], z))
    else:
        coords.insert(
            index_to_insert,
            (
                vertex_as_tuple[0],
                vertex_as_tuple[1],
            ),
        )

    return LineString(coords)


def add_topological_point(
    geom: LineString,
    point: Point,
    tolerance: float = 0.0,
) -> LineString:
    """Add new vertex to geometry if it resides on a segment.

    If `point` does not intersect any segment (at the given distance tolerance)
    the geometry is returned unchanged.

    If `point` is already a vertex in the geometry it is not added.

    Args:
    ----
        geom: Geometry to add vertices to.
        point: Point to add to `geom`.
        tolerance: Maximum distance the point can be off a segment.

    Returns:
    -------
        Geometry with added vertex, or unchanged geometry if point was not on a
        segment.

    Raises:
    ------
        ValueError: If tolerance is below zero.

    """
    if tolerance < 0:
        msg = "Tolerance should be 0 or above."
        raise ValueError(msg)

    # TODO: implement for polygons/multigeoms?
    segments = explode_line(geom).geoms

    point_2d = force_2d(point)
    intersects_check_geom = point if tolerance == 0 else point.buffer(tolerance)

    vertex_index = 0
    for i in range(len(segments)):
        segment = segments[i]
        point_1 = force_2d(Point(segment.coords[0]))
        point_2 = force_2d(Point(segment.coords[1]))

        if not intersects_check_geom.intersects(segment) or point_2d in {
            point_1,
            point_2,
        }:
            vertex_index += 2
            continue

        return insert_vertex(geom, point, i + 1)

    return geom


def add_topological_points(
    geom: LineString,
    points: Iterable[Point],
    tolerance: float = 0.0,
) -> LineString:
    """Add new vertices to geometry if they reside on a segment.

    If a point does not intersect any segment it is not added to the geometry.

    If a point is already a vertex in the geometry it is not added.

    Args:
    ----
        geom: Geometry to add vertices to.
        points: Points to add to `geom`.
        tolerance: Maximum distance a point can be off a segment.

    Returns:
    -------
        Geometry with added vertices (if any).

    Raises:
    ------
        ValueError: If tolerance is below zero.

    """
    if tolerance < 0:
        msg = "Tolerance should be 0 or above."
        raise ValueError(msg)

    # TODO: implement for polygons/multigeoms?
    processed_geom = deepcopy(geom)
    for point in points:
        processed_geom = add_topological_point(processed_geom, point, tolerance)

    return processed_geom


def snap_to_closest_vertex_or_segment(
    point: Point,
    snap_to: BaseGeometry,
    tolerance: float = 0.0,
    z_behavior: Literal["inherit", "exclude"] = "inherit",
) -> Point:
    """Return point snapped to closest vertex or segment in reference geometry.

    The difference to shapely's snap function is that it only snaps to vertices,
    whereas this also snaps to segments.

    Args:
    ----
        point: Point geometry to snap.
        snap_to: Geometry to snap to.
        tolerance: Maximum distance to snapped point. If distance is above this,
            the point is returned unchanged.
        z_behavior: Describes what should happen if input point has a z
            coordinate. If "inherit", the snapped point will get input point's z
            coordinate, if "exclude" the snapped point will not have a z
            coordinate.


    Returns:
    -------
        Snapped point if it was within the distance tolerance, otherwise the
        unchanged point.

    """
    _, snap_point = nearest_points(point, snap_to)
    if tolerance > 0.0 and point.distance(snap_point) > tolerance:
        return point

    if z_behavior == "inherit" and point.has_z:
        snap_point = Point(snap_point.x, snap_point.y, point.z)

    return snap_point


def _get_vertex_circular(coords: CoordinateSequence, index: int) -> tuple[float, ...]:
    """Get vertex while handling overflowing index by looping around to the start.

    Returns
    -------
        Vertex at given index.

    """
    if index < 0:
        return coords[index]

    if index < len(coords):
        return coords[index]

    return coords[(index % len(coords)) + 1]


def split_line_at_distances(
    line: LineString,
    distances: list[float],
) -> list[LineString]:
    """Split a LineString at distances measured along the line.

    Returns
    -------
        List of LineString segments resulting from the split.

    """
    if not distances:
        return [line]

    coords = list(line.coords)

    result_segments: list[LineString] = []

    current_coords: list[tuple[float, ...]] = [coords[0]]

    distance_iter = iter(sorted(set(distances)))
    next_split = next(distance_iter, None)

    accumulated = 0.0

    for start_coord, end_coord in pairwise(coords):
        segment = LineString([start_coord, end_coord])

        segment_length = segment.length
        segment_end_distance = accumulated + segment_length

        while (
            next_split is not None and accumulated < next_split < segment_end_distance
        ):
            relative_distance = next_split - accumulated

            split_point = segment.interpolate(relative_distance)

            split_coord = (split_point.x, split_point.y)

            current_coords.append(split_coord)

            result_segments.append(LineString(current_coords))

            current_coords = [split_coord]

            next_split = next(distance_iter, None)

        if next_split is not None and np.isclose(next_split, segment_end_distance):
            current_coords.append(end_coord)

            result_segments.append(LineString(current_coords))

            current_coords = [end_coord]

            next_split = next(distance_iter, None)

            continue

        current_coords.append(end_coord)

        accumulated = segment_end_distance

    if len(current_coords) > 1:
        result_segments.append(LineString(current_coords))

    return result_segments


def remove_holes(
    geom: Polygon | MultiPolygon,
    *,
    area_threshold: float = 0.0,
) -> Polygon | MultiPolygon:
    """Remove interior rings of a polygon.

    Optionally set an area threshold to filter only small holes.

    Returns
    -------
        (Multi)Polygon with holes removed.

    """
    if geom.is_empty:
        return type(geom)()

    return _modify_geometry_and_handle_multigeometries(
        geom,
        lambda poly: Polygon(
            shell=poly.exterior,
            holes=[
                interior
                for interior in poly.interiors
                if Polygon(interior).area > area_threshold
            ],
        ),
    )


def line_mean_direction(
    geom: LineString | MultiLineString,
    *,
    unit: Literal["degrees", "radians"] = "degrees",
) -> float:
    """Calculate mean direction of each line segment in a linestring.

    Args:
    ----
        geom: (Multi)LineString to calculate mean direction of.
        unit: Whether to return value in degrees or radians.

    Returns:
    -------
        Calculated mean value.

    """
    segments = explode_line(geom).geoms
    return (
        mean([segment_direction(segment, unit=unit) for segment in segments])
        if len(segments) > 0
        else 0.0
    )


def angle_difference(a: float, b: float) -> float:
    """Return the difference between two angles.

    Inputs are in degrees. Angles are treated cyclically, such that
    the difference between 359° and 1° is 2°.

    Returns
    -------
        The difference between the two angles in degrees, always between 0 and
        180.

    """
    return abs((a - b + 180) % 360 - 180)


def smooth_around_connection_point_of_two_lines(
    line_1: LineString,
    line_2: LineString,
    connection_point: Point,
    distance: float,
    *,
    spline_subdivisions: int = 10,
) -> tuple[LineString, LineString]:
    """Smooth vertices in two LineStrings around their shared connection point.

    Both the lines are cut around their shared connection point by the given distance,
    and a Catmull-Rom spline is added to the end of each line, created from the
    cut points, travelling through the connection point.

    If either line is empty, or the given connection point is not actually at the
    lines' boundary, the lines are return unchanged.

    Args:
    ----
        line_1: Line A to smooth.
        line_2: Line B to smooth.
        connection_point: Shared connection point around which the lines will be
            smoothed.
        distance: Distance along each line to replace with the smoothed curve.
            If a line is shorter than the given distance, a smaller distance is
            used.
        spline_subdivisions: Number of subdivisions used when generating the
            Catmull-Rom spline.

    Returns:
    -------
        A tuple containing the smoothed first and second lines.

    Raises:
    ------
        ValueError: If distance is not greater than zero or if spline_subdivisions is
            less than one.

    """
    if line_1.is_empty or line_2.is_empty:
        return line_1, line_2

    if distance <= 0:
        msg = "Distance must be greater than zero."
        raise ValueError(msg)

    if spline_subdivisions < 1:
        msg = "Subdivisions must be 1 or above."
        raise ValueError(msg)

    # Check that given connection point can actually be used
    boundary_intersection = line_1.boundary.intersection(line_2.boundary)

    if boundary_intersection.is_empty:
        return line_1, line_2

    if not connection_point.intersects(boundary_intersection):
        return line_1, line_2

    # Force lines' vertex order to be oriented from line_1 -> connection -> line_2
    line_1 = orient_line_toward_point(
        line_1,
        connection_point,
        connection_at_end=True,
    )

    line_2 = orient_line_toward_point(
        line_2,
        connection_point,
        connection_at_end=False,
    )

    # In case either line is shorter than the given distance, adapt the
    # used distance.
    length_1 = line_1.length
    length_2 = line_2.length

    distance_1 = min(distance, length_1 - 0.1)
    distance_2 = min(distance, length_2 - 0.1)

    if distance_1 <= 0.0 or distance_2 <= 0.0:
        # TODO: we could still smooth the other line even if one distance is
        # negative
        return line_1, line_2

    interpolated_1 = line_1.interpolate(length_1 - distance_1)
    interpolated_2 = line_2.interpolate(distance_2)

    # Cut off the portions of the lines which we're going to replace with a
    # smoothed curve.
    line_1_prefix = substring(
        line_1,
        0.0,
        length_1 - distance_1,
    )

    line_2_suffix = substring(
        line_2,
        distance_2,
        length_2,
    )

    # Create smoothed curve between the interpolated points and the connection
    local_curve = LineString(
        [
            interpolated_1.coords[0],
            connection_point.coords[0],
            interpolated_2.coords[0],
        ]
    )

    curve = catmull_rom_smooth(
        local_curve,
        alpha=1.0,
        subdivs=spline_subdivisions,
    )

    # The smoothing retains existing vertices and adds new vertices equal to
    # spline_subdivisions * 2. We can use spline_subdivisions as an index to
    # "split" the smoothed curve in half and then add the split parts to the
    # cut lines.
    connection_index = spline_subdivisions
    curve_coords = list(curve.coords)

    curve_to_connection = LineString(curve_coords[: connection_index + 1])
    curve_from_connection = LineString(curve_coords[connection_index:])

    result_1 = concatenate_lines(
        line_1_prefix,
        curve_to_connection,
    )

    result_2 = concatenate_lines(
        curve_from_connection,
        line_2_suffix,
    )

    return result_1, result_2


def orient_line_toward_point(
    line: LineString,
    connection: Point,
    *,
    connection_at_end: bool,
) -> LineString:
    """Change line vertex order such that the given point is at the given end.

    If line is already oriented as correctly, it'll be unchanged.

    Args:
    ----
        line: LineString to orient.
        connection: Point towards which to orient the line to. Has to be either
            the start or end point of the given line.
        connection_at_end: If true, line will be oriented so that the connection
            point is the end point of the line, if false it'll be the start point.

    Returns:
    -------
        Oriented line.

    Raises:
    ------
        GeometryOperationError: If given connection point is not a boundary point
            of the line.

    """
    start = get_point(line, 0)
    end = get_point(line, -1)

    case_a = end if connection_at_end else start
    case_b = start if connection_at_end else end

    if connection == case_a:
        return line

    if connection == case_b:
        return line.reverse()

    msg = "Connection point is not an end point of the LineString."
    raise GeometryOperationError(msg)


def concatenate_lines(
    a: LineString,
    b: LineString,
) -> LineString:
    """Concatenate two LineStrings into a single LineString.

    Args:
    ----
        a: First LineString.
        b: Second LineString.

    Returns:
    -------
        Concatenated LineString.

    Note:
    ----
        This function can produce self-intersecting lines, f.e. if the lines
        are connected but have reverse orientation.

    """
    has_z = a.has_z or b.has_z
    ca = get_coordinates(a, include_z=has_z)
    cb = get_coordinates(b, include_z=has_z)

    if np.array_equal(ca[-1], cb[0]):
        coords = np.concatenate((ca, cb[1:]))
    else:
        coords = np.concatenate((ca, cb))

    return cast("LineString", linestrings(coords))


def make_valid_ensure_polygon(geom: Polygon) -> Polygon:
    """Make a polygon valid and ensure the result is a polygon.

    If the repaired polygon forms a multipolygon or a geometrycollection, the
    largest polygonal part is chosen.

    If the polygon can't be repaired into a valid polygon, the original invalid
    geometry is returned.

    Args:
    ----
        geom: Polygon to repair.

    Returns:
    -------
        Repaired polygon (or empty polygon if it couldn't be repaired).

    """
    if geom.is_valid:
        return geom

    repaired = make_valid(geom)

    if isinstance(repaired, Polygon):
        return repaired

    polygons: list[Polygon] = []
    if isinstance(repaired, MultiPolygon):
        polygons = list(repaired.geoms)
    elif isinstance(repaired, GeometryCollection):
        polygons = [g for g in repaired.geoms if isinstance(g, Polygon)]

    if polygons:
        if len(polygons) == 1:
            return polygons[0]

        return cast("Polygon", largest_part(MultiPolygon(polygons)))

    warn(
        "Geometry could not be repaired into a valid polygon."
        " Returning original geometry.",
        UserWarning,
        stacklevel=2,
    )
    return geom


def make_valid_extract_polygons(
    geom: Polygon,
    *,
    warn_if_unrepairable: bool = True,
) -> Polygon | MultiPolygon:
    """Make a polygon valid and extract only its polygon components.

    If the repaired geometry contains non-polygonal geometries, discard them.

    If polygon can't be repaired into valid (Multi)Polygon, return original
    invalid geometry.

    Args:
    ----
        geom: Polygon to repair.
        warn_if_unrepairable: Whether to warn when the polygon can't be
            repaired and the original geometry is returned.

    Returns:
    -------
        Repaired polygon.

    """
    if geom.is_valid:
        return geom

    repaired = make_valid(geom)

    if isinstance(repaired, (Polygon, MultiPolygon)):
        return repaired

    if isinstance(repaired, GeometryCollection):
        polys = []
        for g in repaired.geoms:
            if isinstance(g, Polygon):
                polys.append(g)
            elif isinstance(g, MultiPolygon):
                polys.extend(g.geoms)

        if polys:
            return MultiPolygon(polys) if len(polys) > 1 else polys[0]

    if warn_if_unrepairable:
        warn(
            "Geometry could not be repaired into valid (multi)polygon."
            " Returning original geometry.",
            UserWarning,
            stacklevel=2,
        )
    return geom


def make_valid_extract_linestrings(
    geom: LineString,
) -> LineString | MultiLineString:
    """Make a linestring valid and extract only its linear components.

    If the repaired geometry contains non-linear elements they are discarded.

    If no linear components remain after repair, the original invalid geometry
    is returned.

    Args:
    ----
        geom: LineString to repair.

    Returns:
    -------
        Repaired geometry.

    """
    if geom.is_valid:
        return geom

    repaired = make_valid(geom)

    if isinstance(repaired, (LineString, MultiLineString)):
        return repaired

    if isinstance(repaired, GeometryCollection):
        lines = []
        for g in repaired.geoms:
            if isinstance(g, LineString):
                lines.append(g)
            elif isinstance(g, MultiLineString):
                lines.extend(g.geoms)

        if lines:
            return MultiLineString(lines) if len(lines) > 1 else lines[0]

    warn(
        "Geometry could not be repaired into valid (multi)linestring."
        " Returning original geometry.",
        UserWarning,
        stacklevel=2,
    )
    return geom


def node_non_simple(
    geom: LineString | MultiLineString,
) -> LineString | MultiLineString:
    """Node non-simple line.

    Simple wrapper around shapely's node function, returns geometry
    unchanged if input is already simple.

    Args:
    ----
        geom: LineString to process.

    Returns:
    -------
        Unchanged linestring if simple, or a multilinestring of noded simple
        components.

    """
    if geom.is_simple:
        return geom

    return node(geom)


def get_connected_segments(
    geom: LineString | MultiLineString,
    vertex: Point,
    tolerance: float = 1e-7,
) -> np.ndarray:
    """Find segments connected to a vertex.

    Args:
    ----
        geom: (Multi)LineString to process.
        vertex: Vertex to find connected line segments for.
        tolerance: Distance threshold for finding if vertex is part of a segment.

    Returns:
    -------
        3D NumPy array of segment coordinate pairs.

    Raises:
        GeometryOperationError: If input geometries have mismatched dimensions.

    """
    if geom.has_z != vertex.has_z:
        msg = (
            f"Input dimensions must match! geom.has_z={geom.has_z}, "
            "vertex.has_z={vertex.has_z}"
        )
        raise GeometryOperationError(msg)

    parts = get_parts(geom)
    coords, line_ids = get_coordinates(parts, return_index=True, include_z=geom.has_z)

    if len(coords) < 2 or vertex.is_empty:  # noqa: PLR2004
        return np.empty((0, 2, coords.shape[1]))

    # Extracting coordinates from a MultiLineString flattens them into a
    # contiguous array. This means there'll be "fake" segments between the
    # linestring parts -> remove them.
    start_points = coords[:-1]
    end_points = coords[1:]

    # Remove pairs which go across two linestrings.
    same_line = line_ids[:-1] == line_ids[1:]

    segment_start_points = start_points[same_line]
    segment_end_points = end_points[same_line]

    # Determine connected segments by calculating whether the distance from the
    # segment start or end points is within the tolerance.
    vertex_coords = np.asarray(vertex.coords[0])

    connected_to_start = (
        np.linalg.norm(segment_start_points - vertex_coords, axis=1) < tolerance
    )
    connected_to_end = (
        np.linalg.norm(segment_end_points - vertex_coords, axis=1) < tolerance
    )

    # Orient segments so that in the output the vertex point will be at index 0
    starts_at_vertex = np.stack(
        [
            segment_start_points[connected_to_start],
            segment_end_points[connected_to_start],
        ],
        axis=1,
    )
    ends_at_vertex = np.stack(
        [
            segment_end_points[connected_to_end],
            segment_start_points[connected_to_end],
        ],
        axis=1,
    )

    return np.vstack([starts_at_vertex, ends_at_vertex])


def get_connected_unit_vectors(
    geom: LineString | MultiLineString,
    vertex: Point,
    tolerance: float = 1e-7,
) -> np.ndarray:
    """Find unit vectors connected to a vertex.

    Z coordinates are ignored and discarded.

    Args:
    ----
        geom: (Multi)LineString to process.
        vertex: Vertex to find connected line segments for.
        tolerance: Distance threshold for finding if vertex is part of a segment.

    Returns:
    -------
        2D NumPy array of unit vectors.

    """
    segments = get_connected_segments(geom, vertex, tolerance)

    if segments.size == 0:
        return np.empty((0, 3 if vertex.has_z else 2))
    vecs = (
        segments[:, 1, :]  # End points
        - segments[:, 0, :]  # Vertex
    )

    # We are dealing with 2D maps, so let's not make Z ruin lengths
    vecs_2d = (
        segments[:, 1, :2]  # End points
        - segments[:, 0, :2]  # Vertex
    )

    norms = np.linalg.norm(vecs_2d, axis=1, keepdims=True)

    # Ensure we don't divide by 0
    valid = (norms > tolerance).ravel()

    # Normalize vectors
    return vecs[valid] / norms[valid]


def create_crossing_line_at_vertex(
    geom: LineString | MultiLineString,
    point: Point,
    length: float,
    tolerance: float = 1e-7,
) -> LineString:
    """Create a new line which travels through given point without overlapping geom.

    Args:
    ----
        geom: (Multi)LineString to process.
        point: Vertex to find connected line segments for.
        length: Length of new line.
        tolerance: Distance threshold for finding if vertex is part of a segment.

    Returns:
    -------
        LineString which travels through the given point such that there is no
            overlap with geom segments. Always consists of three vertices.

    """
    vectors = get_connected_unit_vectors(geom, point, tolerance=tolerance)

    if vectors.shape[0] == 0:
        return LineString()

    vertex_coords = np.array(point.coords[0][:2])  # Take only x and y

    if vectors.shape[0] == 1:
        # Only 1 segment -> just use perpendicular angle.
        vec = vectors[0, :2]
        crossing_unit_vector = np.array([-vec[1], vec[0]])
    else:
        # 2+ segments -> we find the largest open angle between segments and
        # cut through it.
        angles = np.arctan2(vectors[:, 1], vectors[:, 0])

        # Change all angles between 0-pi
        axial_angles = angles % np.pi

        # Sort, this ends up with sorting counter-clockwise.
        axial_angles.sort()

        gaps_between_angles = axial_angles[1:] - axial_angles[:-1]
        leftover_gap = (axial_angles[0] + np.pi) - axial_angles[-1]

        gaps = np.append(gaps_between_angles, leftover_gap)
        largest_gap_index = np.argmax(gaps)

        start_angle = axial_angles[largest_gap_index % len(axial_angles)]
        largest_gap_bisecting_angle = start_angle + (gaps[largest_gap_index] / 2.0)

        crossing_unit_vector = np.array(
            [
                np.cos(largest_gap_bisecting_angle),
                np.sin(largest_gap_bisecting_angle),
            ]
        )

    start_point = vertex_coords - (length / 2.0 * crossing_unit_vector)
    end_point = vertex_coords + (length / 2.0 * crossing_unit_vector)

    return LineString([start_point, vertex_coords, end_point])


def _get_shared_points(
    coords: np.ndarray,
    geom_idx: np.ndarray,
    *,
    precision: int | None = None,
) -> np.ndarray:
    if coords.size == 0:
        return np.array([], dtype="object")

    if precision is not None:
        coords = np.round(coords, precision)

    # We use a numpy memory trick to deduplicate coordinates. This is faster
    # than using just np.unique(). Doing this requires setting potential -0.0
    # value explicitly to 0.0.
    # ref: https://stackoverflow.com/a/16973510
    coords[coords == 0.0] = 0.0

    # First we remove duplicate coordinates inside a single geometry. This eliminates
    # straight up invalid duplicate vertices, but also valid self-loops, which should
    # not be counted as shared.
    stacked = np.column_stack([coords, geom_idx])
    stacked_contiguous = np.ascontiguousarray(stacked)
    bytes_per_row = stacked_contiguous.dtype.itemsize * stacked_contiguous.shape[1]
    void_view = stacked_contiguous.view(np.dtype((np.void, bytes_per_row))).ravel()
    _, unique_pair_indexes = np.unique(void_view, return_index=True)

    # Now we disregard the geometry indices and find duplicated coordinates.
    cleaned_coords = coords[unique_pair_indexes]
    coords_contiguous = np.ascontiguousarray(cleaned_coords)
    bytes_per_row = coords_contiguous.dtype.itemsize * coords_contiguous.shape[1]
    void_view = coords_contiguous.view(np.dtype((np.void, bytes_per_row))).ravel()

    # Get the count of each coordinate pair.
    _, unique_indexes, counts = np.unique(
        void_view, return_index=True, return_counts=True
    )

    shared_coords = cleaned_coords[unique_indexes[counts > 1]]

    if shared_coords.size == 0:
        return np.array([], dtype="object")

    return cast("np.ndarray", points(shared_coords))


def get_topological_points(
    input_data: GeoDataFrame | GeoSeries,
    *,
    force_to_2d: bool = True,
    precision: int | None = None,
) -> np.ndarray:
    """Find all topological points in a GeoSeries or GeoDataFrame.

    Topological point referring to a point which is shared by two or more
    geometries in the GeoSeries.

    Args:
    ----
        input_data: The GeoDataFrame or GeoSeries to find topological points in.
        force_to_2d: Whether to find and return points as 2d geometries.
        precision: Optional decimal precision to determine vertex matches.

    Returns:
    -------
        List of all the topological points (if any).

    Note:
    ----
        If you dealing with a linestring network the lines are split into
        separate features at junctions you might want to consider using
        get_line_connection_points(), which is slightly more efficient.


    """
    # TODO: BEFORE RELEASE: is the name accurate? should topological points
    # also include points situated on a segment?
    if input_data.empty:
        return np.array([], dtype="object")

    geoms = input_data.geometry.to_numpy()

    if geoms.size == 0:
        return np.array([], dtype="object")

    include_z = bool(not force_to_2d and has_z(geoms).any())

    coords, geom_idx = get_coordinates(
        geoms,
        include_z=include_z,
        return_index=True,
    )

    return _get_shared_points(coords, geom_idx, precision=precision)


def get_line_connection_points(
    input_data: GeoDataFrame | GeoSeries,
    *,
    force_to_2d: bool = True,
    precision: int | None = None,
) -> np.ndarray:
    """Find all line endpoints which connect to another line endpoint(s).

    Args:
    ----
        input_data: The GeoDataFrame or GeoSeries to find connection points in.
        force_to_2d: Whether to find and return points as 2d geometries.
        precision: Optional decimal precision to determine vertex matches.

    Returns:
    -------
        List of all the connection points (if any).


    """
    if input_data.empty:
        return np.array([], dtype="object")

    geoms = input_data.geometry.to_numpy()

    if geoms.size == 0:
        return np.array([], dtype="object")

    include_z = bool(not force_to_2d and has_z(geoms).any())

    # Extract raw coordinates. This avoids the overhead of constructing Point
    # geometries which you'd get with get_point().
    coords = get_coordinates(geoms, include_z=include_z)

    if coords.size == 0:
        return np.array([], dtype="object")

    # We find the start and end index positions of each linestring in the array
    # by calculating the cumulative sum of coordinate count.
    n_coords = get_num_coordinates(geoms)
    cumulative_sum = np.cumsum(n_coords)
    start_indexes = cumulative_sum - n_coords
    end_indexes = cumulative_sum - 1

    # Extract start and end coordinates to a 2d array and generate geometry
    # indexes
    coords = np.vstack([coords[start_indexes], coords[end_indexes]])
    geom_indexes = np.tile(np.arange(len(geoms)), 2)

    return _get_shared_points(coords, geom_indexes, precision=precision)


def chaikin_smooth_keep_topology(
    geoseries: GeoSeries,
    iterations: int = 3,
    *,
    extra_skip_coords: SkipCoordsInput,
    distance_threshold: float | None = None,
) -> GeoSeries:
    """Apply smoothing algorithm while keeping topological points unchanged.

    Args:
    ----
        geoseries: GeoSeries to be smoothed.
        iterations: Number of smoothing passes, increase for a smoother result.
            Note that each pass roughly doubles the number of vertices, so
            growth will be exponential. Anything above 6-7 is unlikely to
            produce cartographically meaningful differences and therefore
            unnecessarily increase vertex count.
        extra_skip_coords: Any additional coordinates in addition to
            topological points which should not be smoothed.
        distance_threshold: Segments longer than this threshold skip smoothing.

    Returns:
    -------
        GeoSeries with smoothed geometries, with shared topological points
        unchanged.

    Note:
    ----
        If the input has 3D geometries, they will be changed to 2D geometries.

    """
    # TODO: move this to a different module, probably continuity
    copy = geoseries.copy()

    skipped_coords = set(
        map(tuple, get_coordinates(get_topological_points(copy)).tolist()),
    )

    extra_skip_coords = _normalize_skip_coords(extra_skip_coords)

    if extra_skip_coords:
        skipped_coords.update((point[0], point[1]) for point in extra_skip_coords)

    if iterations <= 0:
        return copy.force_2d()

    return chaikin_smooth_conditional(
        copy.force_2d(),
        skip_coords=skipped_coords,
        iterations=iterations,
        distance_threshold=distance_threshold,
    )


def gaussian_smooth(  # noqa: PLR0915
    line_geoms: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Smooth linestrings using a gaussian function.

    Args:
    ----
        line_geoms: Array of linestring geometries.
        sigma: Affects gaussian filter strength, higher values cause stronger
            smoothing.

    Returns:
    -------
        Array of smoothed linestring geometries.

    Raises:
    ------
        GeometryOperationError: If any input geometry has zero length or less
            than 2 vertices.

    """
    line_geoms = np.asarray(line_geoms, dtype=object)
    line_count = len(line_geoms)
    if line_count == 0:
        return line_geoms.copy()

    all_coords, line_indexes = get_coordinates(line_geoms, return_index=True)
    is_closed_per_line = is_closed(line_geoms)
    counts_per_line = get_num_coordinates(line_geoms)

    if np.any(counts_per_line < 2):  # noqa: PLR2004
        msg = "All geometries must contain at least 2 vertexes."
        raise GeometryOperationError(msg)

    # We respace existing vertices to a consistent interval for better
    # smoothing results.

    # We could use shapely.interpolate() to achieve this more simply, but
    # instead we do it "manually" to make this significantly (10x) faster.

    # Calculate segment lengths in each line to use their mean for respacing
    segment_vectors = np.diff(all_coords, axis=0)
    segment_lengths = np.linalg.norm(segment_vectors, axis=1)

    # Because we extract all the coordinates in all the geometries to a
    # contiguous array, there's "fake" segments between the linestrings.
    # Identify these and set their length at zero.
    same_line = line_indexes[1:] == line_indexes[:-1]
    segment_lengths[~same_line] = 0.0

    # We calculate the cumulative distance at each vertex, to be used for
    # interpolation later.

    # Insert 0 at cumulative segment lengths to match vertex count
    cumulative_all = np.insert(np.cumsum(segment_lengths), 0, 0.0)
    line_start_point_indexes = np.searchsorted(line_indexes, np.arange(line_count))
    line_end_point_indexes = (
        np.searchsorted(
            line_indexes,
            np.arange(line_count),
            side="right",
        )
        - 1
    )

    # Get cumulative distance at each vertex
    cumulative_distances = (
        cumulative_all - cumulative_all[line_start_point_indexes][line_indexes]
    )

    total_lengths = cumulative_distances[line_end_point_indexes]

    if np.any(total_lengths) == 0:
        msg = "Geometries with no length found."
        raise GeometryOperationError(msg)

    line_index_per_vertex = line_start_point_indexes[line_indexes]
    line_start_offset_per_vertex = np.arange(len(all_coords)) - line_index_per_vertex

    # Calculate mean segment length of each line
    mean_segment_lengths = total_lengths / np.maximum(1, counts_per_line - 1)

    new_cumulative_target_distances = (
        line_start_offset_per_vertex * mean_segment_lengths[line_indexes]
    )

    # Since we're dealing with one large contiguous array where each line's
    # vertexes' cumulative distances start from 0, and we want to use np.interp
    # which expects values to keep growing we jump the distance values by each
    # line's index by a large number (which is larger than any linestring's
    # length) ensuring we have a contiguously growing array.
    max_distance = (
        np.max(cumulative_distances) if len(cumulative_distances) > 0 else 0.0
    )
    multiplier = max_distance + 1.0

    shifted_original = cumulative_distances + line_indexes * multiplier
    shifted_target = new_cumulative_target_distances + line_indexes * multiplier

    respaced_coords = np.empty_like(all_coords)
    # Interpolate x
    respaced_coords[:, 0] = np.interp(
        shifted_target,
        shifted_original,
        all_coords[:, 0],
    )

    # Interpolate y
    respaced_coords[:, 1] = np.interp(
        shifted_target,
        shifted_original,
        all_coords[:, 1],
    )

    # Calculate how many neighboring vertices the filtering considers
    filter_intervals = np.round(4 * sigma / mean_segment_lengths).astype(int)

    # Ensure interval is below the vertex count
    max_filter_intervals = counts_per_line - 1
    filter_intervals = np.minimum(filter_intervals, max_filter_intervals)

    # Adjust used sigma if line is too short
    line_sigmas = np.where(
        filter_intervals == max_filter_intervals,
        filter_intervals * mean_segment_lengths / 4.0,
        sigma,
    )

    lines_coords = np.split(respaced_coords, line_start_point_indexes[1:])
    smoothed_coords = []

    for i in range(line_count):
        line_coords = lines_coords[i]
        k = filter_intervals[i]

        if k == 0:
            # Smoothing will do nothing, exit early.
            smoothed_coords.append(line_coords)
            continue

        # Create gaussian kernel normalized to sum to 1.0
        k_range = np.arange(-k, k + 1)
        weights = np.exp(-0.5 * (k_range / line_sigmas[i]) ** 2)
        weights /= weights.sum()

        # Pad endpoints by k to stop losing vertices
        if is_closed_per_line[i]:
            # Drop duplicated bounding vertex
            padded = np.pad(line_coords[:-1], ((k, k), (0, 0)), mode="wrap")
        else:
            padded = np.pad(line_coords, ((k, k), (0, 0)), mode="edge")

        # Apply gaussian kernel
        x_smoothed = np.convolve(padded[:, 0], weights[::-1], mode="valid")
        y_smoothed = np.convolve(padded[:, 1], weights[::-1], mode="valid")
        smoothed = np.column_stack([x_smoothed, y_smoothed])

        if is_closed_per_line[i]:
            smoothed = np.vstack([smoothed, smoothed[0]])
        else:
            # Restore original endpoints
            smoothed[0] = line_coords[0]
            smoothed[-1] = line_coords[-1]

        smoothed_coords.append(smoothed)

    flat_smoothed_coords = np.vstack(smoothed_coords)

    return cast("np.ndarray", linestrings(flat_smoothed_coords, indices=line_indexes))


def line_length_weighted_directions(
    geoms: np.ndarray,
    *,
    unit: Literal["degrees", "radians"] = "degrees",
) -> np.ndarray:
    """Calculate length-weighted mean direction for an array of LineStrings in parallel.

    Args:
    ----
        geoms: NumPy array of LineString geometries.
        unit: Output angle unit, either "degrees" or "radians".

    Returns:
    -------
        NumPy array of length-weighted mean directions.

    """
    geom_count = len(geoms)
    if geom_count == 0:
        return np.array([], dtype=np.float64)

    coords, coord_indices = get_coordinates(geoms, return_index=True)

    if len(coords) < 2:  # noqa: PLR2004
        return np.zeros(geom_count, dtype=np.float64)

    same_line_mask = coord_indices[1:] == coord_indices[:-1]

    segment_start_points = coords[:-1][same_line_mask]
    segment_end_points = coords[1:][same_line_mask]

    segment_geom_index = coord_indices[:-1][same_line_mask]

    dx = segment_end_points[:, 0] - segment_start_points[:, 0]
    dy = segment_end_points[:, 1] - segment_start_points[:, 1]
    lengths = np.hypot(dx, dy)

    non_zero = lengths > 0
    if not np.any(non_zero):
        return np.zeros(geom_count, dtype=np.float64)

    dx = dx[non_zero]
    dy = dy[non_zero]
    lengths = lengths[non_zero]
    segment_geom_index = segment_geom_index[non_zero]

    angles = np.arctan2(dy, dx)

    cos_2 = lengths * np.cos(2 * angles)
    sin_2 = lengths * np.sin(2 * angles)

    sum_cos_2 = np.bincount(segment_geom_index, weights=cos_2, minlength=geom_count)
    sum_sin_2 = np.bincount(segment_geom_index, weights=sin_2, minlength=geom_count)

    mean_angles = 0.5 * np.arctan2(sum_sin_2, sum_cos_2)

    if unit == "degrees":
        deg = np.degrees(mean_angles) % 180.0
        return np.where(np.isclose(deg, 180.0), 0.0, deg)

    rad = mean_angles % np.pi
    return np.where(np.isclose(rad, np.pi), 0.0, rad)


def mean_segment_lengths(
    geoms: np.ndarray,
) -> np.ndarray:
    """Calculate the mean segment length for an array of LineStrings.

    Args:
        geoms: NumPy array of LineString geometries.

    Returns:
        NumPy array of mean segment lengths.

    """
    geom_count = len(geoms)
    if geom_count == 0:
        return np.array([], dtype=np.float64)

    lengths = length(geoms)
    segment_count = get_num_coordinates(geoms) - 1

    return np.divide(
        lengths,
        segment_count,
        out=np.zeros(geom_count, dtype=np.float64),
        where=segment_count > 0,
    )


def circular_direction_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the angular difference between directions in degrees.

    Directions are treated as circular between 0-180 i.e. so 179° and 1°
    are 2° apart.

    Returns
    -------
        NumPy array of calculated differences.

    """
    # TODO: BEFORE RELEASE: not really a geometry function per se, but
    # we don't really have a generic "math" module either and utils are
    # one package up
    difference = np.abs(b - a) % 180
    return np.minimum(difference, 180 - difference)


def build_collinear_chains(
    line_geoms: np.ndarray,
    line_directions: np.ndarray,
    allowed_direction_difference: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Group intersecting, approximately collinear lines into chains.

    Args:
    ----
    line_geoms: NumPy array of LineString geometries.
    line_directions: Orientation of each line in degrees.
    allowed_direction_difference: Maximum angular difference in between
        intersecting lines for them to be connected. These are expected to be in
        degrees and between 0-180.

    Returns:
    -------
        A tuple of chain IDs for the input lines and merged chain geometries.
        Each chain ID indexes its corresponding geometry in the second array.
        Merged geometries may be LineStrings or MultiLineStrings.

    """
    source_ids, target_ids = query_tree(
        line_geoms,
        line_geoms,
        predicate="intersects",
    )

    within_direction_difference = (source_ids != target_ids) & (
        circular_direction_difference(
            line_directions[source_ids],
            line_directions[target_ids],
        )
        <= allowed_direction_difference
    )

    adjacency_matrix = csr_matrix(
        (
            np.ones(np.count_nonzero(within_direction_difference), dtype=bool),
            (
                source_ids[within_direction_difference],
                target_ids[within_direction_difference],
            ),
        ),
        shape=(len(line_geoms), len(line_geoms)),
    )

    _, chain_ids = connected_components(
        adjacency_matrix,
        directed=False,
        return_labels=True,
    )

    # multilinestrings expects its indices in increasing order, so sort the
    # parts by chain ID.
    parts, line_ids = get_parts(line_geoms, return_index=True)
    part_chain_ids = chain_ids[line_ids]
    order = np.argsort(part_chain_ids, kind="stable")

    chain_geoms = line_merge(
        multilinestrings(parts[order], indices=part_chain_ids[order])
    )

    return cast("np.ndarray", chain_ids), cast("np.ndarray", chain_geoms)


def get_contiguous_line_components(
    geoms: np.ndarray,
    precision: int | None = 6,
    break_points: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify contiguous sets of LineStrings.

    Lines belong to the same contiguous set of lines when they connect to each
    other with a node of degree two i.e. a threeway (or more) junction or a
    deadend is the endpoint of a chain.

    Only endpoints are considered, so if a line crosses through a segment
    of another line this does not count as a chain stopping.

    Args:
    ----
        geoms: NumPy array of LineStrings.
        precision: Number of decimal places used to round endpoint coordinates
            before comparing them. Use None for exact coordinate matching.
            Rounding does not modify the input geometries.
        break_points: NumPy array of Points where a contiguous line always ends.

    Returns:
    -------
        A tuple of NumPy arrays. The first one contains contiguous line
        component ids, matching every line in the input geometries with what
        contiguous line it is a part of (a single geometry can also constitute
        its own contigous line). The second one contains the node degree of
        each endpoint.

    """
    n = len(geoms)
    if n == 0:
        return np.array([], dtype="int64"), np.array([], dtype="int64")

    # Get endpoint coordinates while avoiding constructing Point objects.
    coords = get_coordinates(geoms)
    coordinate_count = get_num_coordinates(geoms)
    cumulative_sum = np.cumsum(coordinate_count)
    start_indexes = cumulative_sum - coordinate_count
    end_indexes = cumulative_sum - 1
    coords = np.vstack([coords[start_indexes], coords[end_indexes]])
    if break_points is not None:
        coords = np.vstack([coords, get_coordinates(break_points)])

    if precision is not None:
        coords = np.round(coords, precision)

    structured_coords = np.empty(
        len(coords), dtype=[("x", coords.dtype), ("y", coords.dtype)]
    )
    structured_coords["x"] = coords[:, 0]
    structured_coords["y"] = coords[:, 1]

    # Assign id to each coordinate pair, with duplicates sharing an id
    _, node_ids = np.unique(structured_coords, return_inverse=True)

    # Build graph edges from indices. Ids after line endpoints are break points
    u, v = node_ids[:n], node_ids[n : 2 * n]
    break_node_ids = node_ids[2 * n :]

    n_nodes = node_ids.max() + 1

    node_degrees = np.bincount(node_ids[: 2 * n], minlength=n_nodes)

    # Split the graph at junctions and deadends by assigning a new unique node
    # id, isolating contiguous line segments.
    is_chain_end = node_degrees != 2  # noqa: PLR2004
    is_chain_end[break_node_ids] = True
    mask_u = is_chain_end[u]
    mask_v = is_chain_end[v]

    next_id = n_nodes

    # Count how many new ids are overwritten
    num_u = np.sum(mask_u)
    num_v = np.sum(mask_v)

    # Give junction and deadend nodes a new id
    u[mask_u] = np.arange(next_id, next_id + num_u)
    next_id += num_u
    v[mask_v] = np.arange(next_id, next_id + num_v)
    next_id += num_v

    adjacency_matrix = coo_matrix(
        (np.ones(n, dtype=bool), (u, v)),
        shape=(next_id, next_id),
    )

    # Group contiguous line segments (components) with ids
    _, component_ids = connected_components(adjacency_matrix, directed=False)

    return component_ids[u], node_degrees


def _simplify_coords_vw_keep(
    coords: np.ndarray,
    tolerance: float,
    keep_coords: set[tuple[float, ...]],
) -> np.ndarray:
    keep_idx = simplify_coords_vw_idx(coords, tolerance)

    if keep_coords:
        drop_mask = np.ones(len(coords), dtype=bool)
        drop_mask[keep_idx] = False
        drop_idx = drop_mask.nonzero()[0]

        restore_idx = [
            i for i in drop_idx.tolist() if tuple(coords[i].tolist()) in keep_coords
        ]

        if restore_idx:
            keep_idx = np.sort(
                np.concatenate([keep_idx, restore_idx]).astype(np.int64),
            )

    return coords[keep_idx]


def visvalingam_whyatt_simplify_conditional(
    geoms: GeoSeries,
    tolerance: float,
    *,
    skip_coords: SkipCoordsInput = None,
) -> GeoSeries:
    """Simplify polygons using the Visvalingam-Whyatt algorithm.

    Additionally you can pass a set of coordinates which will always be kept
    unchanged in the output.

    Args:
    ----
        geoms: Polygons to simplify.
        tolerance: Area tolerance for the simplification algorithm.
        skip_coords: List of points to skip. If a corresponding coordinate exists
            in the input geometry, it is guaranteed to remain unchanged.

    Returns:
    -------
        Simplified geometries.

    """
    keep_set = _normalize_skip_coords(skip_coords)

    simplified_geoms = []
    for polygon in geoms:
        rings = []
        for ring in [polygon.exterior, *polygon.interiors]:
            coords = get_coordinates(ring, include_z=ring.has_z)
            simplified = _simplify_coords_vw_keep(coords, tolerance, keep_set)

            # If a ring collapses the less than 3 vertices, don't change it
            rings.append(simplified if len(simplified) >= 3 else coords)  # noqa: PLR2004

        repaired = make_valid_extract_polygons(
            Polygon(rings[0], rings[1:]),
            warn_if_unrepairable=False,
        )
        simplified_geoms.append(repaired if repaired.is_valid else polygon)

    return GeoSeries(simplified_geoms, index=geoms.index, crs=geoms.crs)


def union_by_predicate(
    geoms: np.ndarray | GeoSeries,
    others: np.ndarray | GeoSeries,
    predicate: Literal[
        "intersects",
        "within",
        "contains",
        "overlaps",
        "crosses",
        "touches",
        "covers",
        "covered_by",
        "contains_properly",
    ],
    *,
    exclusive: bool = False,
) -> np.ndarray:
    """For each input geometry union `others` geometries which satisfy the predicate.

    Args:
    ----
        geoms: Geometries to find related geometries for.
        others: Geometries to union.
        predicate: Spatial predicate to find related geometries by.
        exclusive: If True, only `others` geometries which meet the predicate
            for only one input geometry are unioned.

    Returns:
    -------
        Array with a geometry per input geometry.

    """
    geoms = np.asarray(geoms, dtype=object)
    others = np.asarray(others, dtype=object)

    unions = np.full(len(geoms), GeometryCollection(), dtype=object)

    target_positions, source_positions = STRtree(others).query(
        geoms,
        predicate=predicate,
    )

    if exclusive:
        only_one_match = (
            np.bincount(source_positions, minlength=len(others))[source_positions] == 1
        )
        target_positions = target_positions[only_one_match]
        source_positions = source_positions[only_one_match]

    # Sort so that each target's sources are adjacent
    order = np.argsort(target_positions, kind="stable")
    target_positions = target_positions[order]
    source_positions = source_positions[order]

    matched_targets, group_start_positions, group_sizes = np.unique(
        target_positions,
        return_index=True,
        return_counts=True,
    )
    matched_unions = np.empty(len(matched_targets), dtype=object)

    # Go over groups by sizes to allow for processing in batches utilizing
    # vectorization and parallelization
    for size in np.unique(group_sizes):
        rows = np.flatnonzero(group_sizes == size)
        batch = group_start_positions[rows][:, None] + np.arange(size)
        matched_unions[rows] = union_all_by_row(others[source_positions[batch]])

    unions[matched_targets] = matched_unions

    return unions


def extract_interior_rings_of_union(geoms: np.ndarray | GeoSeries) -> np.ndarray:
    """Return interior rings of a union of input geometries as Polygons.

    This is useful in case polygons have (mostly) shared edges with gaps in
    between for extracting the gaps.

    Args:
    ----
        geoms: Polygons to combine and extract from.

    Returns:
    -------
        Array of interior rings as Polygons.

    """
    geoms = np.asarray(geoms, dtype=object)
    geoms = geoms[~is_empty(geoms)]

    if len(geoms) == 0:
        return np.empty(0, dtype=object)

    # Union boundaries and polygonize, this is faster than unioning polygons
    # directly on larger geometries.
    faces = get_parts(polygonize([union_all(boundary(geoms))]))

    # We find which faces are uncovered by the non-unioned geometries and
    # select those

    polygon_positions, _ = STRtree(geoms).query(
        # check against point on surface as an optimization
        point_on_surface(faces),
        predicate="intersects",
    )

    uncovered = np.ones(len(faces), dtype=bool)
    uncovered[polygon_positions] = False

    return np.asarray(
        polygons(
            get_exterior_ring(faces[uncovered]),
        ),
        dtype=object,
    )


def _merge_invalid_part_to_largest(
    part: Polygon,
    largest: Polygon,
) -> BaseGeometry:
    adjacency_distance = oriented_envelope_dimensions(part).height

    adjacent_largest_parts = part.buffer(adjacency_distance).intersection(largest)
    combined = union_all([adjacent_largest_parts, part]).buffer(0.1).segmentize(0.1)

    line = centerline(combined)

    if not isinstance(line, MultiLineString | LineString) or line.is_empty:
        return combined

    # If we get a multilinestring, pick the longest line out of the ones which
    # touch the original parts
    touching = [part for part in get_parts(line) if part.intersects(part)]

    if not touching:
        return combined

    longest = max(touching, key=lambda part: part.length)

    clipped = longest.intersection(part.buffer(adjacency_distance))

    width = minimum_width(part).length
    return clipped.buffer(width * 0.5, quad_segs=8)


def make_valid_merge_parts(
    geoms: np.ndarray | GeoSeries,
) -> np.ndarray:
    """Repair invalid polygons by merging the small pieces back to the largest.

    Valid geometries are returned as is.

    If the geometry cannot be repaired by merging, it is made valid and used as is.

    Args:
    ----
        geoms: Geometries to repair.

    Returns:
    -------
        Repaired geometries.

    """
    result = np.array(geoms, dtype=object)
    invalid = np.flatnonzero(~is_valid(result))

    for idx in invalid:
        parts = sorted(
            (
                part
                for part in get_parts(make_valid(result[idx]))
                if isinstance(part, Polygon) and not part.is_empty
            ),
            key=lambda part: part.area,
            reverse=True,
        )

        if not parts:
            continue

        largest = parts[0]
        merged = union_all(
            [
                largest,
                *(_merge_invalid_part_to_largest(bit, largest) for bit in parts[1:]),
            ]
        )

        if not merged.is_valid:
            warn(
                "Polygon could not be repaired by merging its parts,"
                " using largest part.",
                UserWarning,
                stacklevel=2,
            )
            merged = make_valid_ensure_polygon(cast("Polygon", merged))

        result[idx] = merged

    return result


def _centerline_voronoi_ridges(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # We build the diagram ourself (over using Voronoi directly) as an
    # optimization
    triangles = Delaunay(points)

    # Extract triangle vertices
    a, b, c = triangles.points[triangles.simplices].transpose(1, 0, 2)

    # Use positions relative to a to simplify the math
    ab_x, ab_y = (b - a).T
    ac_x, ac_y = (c - a).T

    # Build the Voronoi vertices (center of each triangle's circumcircle)
    determinant = 2 * (ab_x * ac_y - ab_y * ac_x)

    # If triangle vertices are on a line the determinant is zero, which leads
    # to inf or nan values. Silence these warnings, centerline will later
    # determine these as being outside of the polygon
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (ac_y * (ab_x**2 + ab_y**2) - ab_y * (ac_x**2 + ac_y**2)) / determinant
        y = (ab_x * (ac_x**2 + ac_y**2) - ac_x * (ab_x**2 + ab_y**2)) / determinant

    # Undo the previous move relative to a.
    vertices = a + np.column_stack((x, y))

    # Form ridges between circumcenters. One ridge per pair of triangles
    # which share an edge

    # Per each triangle edge, triangles.neighbors gives the index of any other
    # triangle that shares the same edge (and for unique edges -1)
    neighbor_ids = triangles.neighbors.ravel()
    # Repeat triangle ids three times to match neighbor indexes
    triangle_ids = np.repeat(np.arange(len(triangles.simplices)), 3)
    # The comparison here does two things. Each triangle pair exists twice in both
    # "directions" (i, j), (j, i). It picks one of the ridges while also
    # removing the non-shared edges (-1)
    is_ridge = neighbor_ids > triangle_ids

    ridges = np.column_stack((triangle_ids[is_ridge], neighbor_ids[is_ridge]))

    # Find ridges with near-zero length
    with np.errstate(invalid="ignore"):
        ridge_lengths = np.hypot(
            *(vertices[ridges[:, 1]] - vertices[ridges[:, 0]]).T,
        )
    zero_length = ridge_lengths < 1e-9  # noqa: PLR2004

    if not zero_length.any():
        return vertices, ridges

    # There are some zero length ridges. These have to be removed, but we first
    # have to merge the vertices they connect so the ridges stay connected.

    # Build a graph of the vertices connected by zero length ridges
    vertex_count = len(vertices)
    merge_graph = csr_matrix(
        (
            np.ones(np.count_nonzero(zero_length), dtype=bool),
            (ridges[zero_length, 0], ridges[zero_length, 1]),
        ),
        shape=(vertex_count, vertex_count),
    )
    # Group connected vertices, the group label becomes the new vertex id
    _, vertex_ids = connected_components(merge_graph, directed=False)
    # Keep one vertex per group
    _, first_ids = np.unique(vertex_ids, return_index=True)
    vertices = vertices[first_ids]

    # Update ridges to use the new vertex ids. Sort so that (i, j) and (j, i)
    # are the same ridge.
    ridges = np.sort(vertex_ids[ridges], axis=1)
    # Zero length ridges now start and end at the same vertex, drop them
    ridges = ridges[ridges[:, 0] != ridges[:, 1]]
    # Drop duplicate ridges created by the merge. Encode each (i, j) pair as a
    # single number to find them.
    _, unique_ids = np.unique(
        ridges[:, 0] * len(vertices) + ridges[:, 1],
        return_index=True,
    )

    return vertices, ridges[unique_ids]


def _chains_to_lines(
    start_nodes: np.ndarray,
    end_nodes: np.ndarray,
    node_coords: np.ndarray,
    chain_ids: np.ndarray,
    degree: np.ndarray,
) -> LineString | MultiLineString:
    edge_count = len(start_nodes)
    if edge_count == 0:
        return LineString()

    # Create range based index for chains, to enable using them as
    # indices
    _, chains = np.unique(chain_ids, return_inverse=True)
    chain_count = int(chains.max()) + 1

    # First we decide an edge to start walking each chain from

    # For each edge find if its first or last node is a junction or a deadend
    # (i.e. a point where a chain ends)
    starts_at_end = degree[:edge_count] != 2  # noqa: PLR2004
    ends_at_end = degree[edge_count:] != 2  # noqa: PLR2004
    touches_end = starts_at_end | ends_at_end

    # Sort edges by chain, with edges touching a chain end first, and take
    # the first edge of each chain
    edge_order = np.lexsort((~touches_end, chains))
    _, first_ids = np.unique(chains[edge_order], return_index=True)
    first_edges = edge_order[first_ids]

    # Start from the end of the first edge which is the chain end
    flip = ends_at_end[first_edges] & ~starts_at_end[first_edges]

    # Extract chains from the entire graph so the BFS later on stops at junctions.
    # This is done by copying the nodes of each chain.
    node_count = len(node_coords)
    copies, copy_ids = np.unique(
        np.tile(chains, 2) * node_count + np.concatenate([start_nodes, end_nodes]),
        return_inverse=True,
    )
    copy_count = len(copies)
    copy_nodes = copies % node_count
    copy_chains = copies // node_count
    copy_starts, copy_ends = copy_ids[:edge_count], copy_ids[edge_count:]

    # Each line starts from the chain end of its first edge. The BFS walk
    # starts from the other end of that edge.
    line_starts = np.where(flip, end_nodes[first_edges], start_nodes[first_edges])
    walk_starts = np.where(flip, copy_starts[first_edges], copy_ends[first_edges])

    # Leave the first edges out of the graph. A BFS goes in both directions
    # at once, so a closed loop has to be cut open to walk it in order.
    walked = np.ones(edge_count, dtype=bool)
    walked[first_edges] = False

    # BFS only takes one starting node, so add an extra root node connected to
    # the walk start of every chain. One BFS from it then walks all chains.
    root = copy_count
    graph = csr_matrix(
        (
            np.ones(np.count_nonzero(walked) + chain_count, dtype=bool),
            (
                np.concatenate([copy_starts[walked], np.full(chain_count, root)]),
                np.concatenate([copy_ends[walked], walk_starts]),
            ),
        ),
        shape=(copy_count + 1, copy_count + 1),
    )
    # The root itself is the first visited node, drop it
    visit_order = breadth_first_order(
        graph,
        root,
        directed=False,
        return_predecessors=False,
    )[1:]

    # Each line is its start node followed by the nodes in walking order
    vertex_nodes = np.concatenate([line_starts, copy_nodes[visit_order]])
    vertex_chains = np.concatenate(
        [np.arange(chain_count), copy_chains[visit_order]],
    )
    # The BFS visits the chains in parallel, so their nodes are mixed in
    # visit_order. Sort by chain to separate them. A stable sort keeps the
    # nodes of each chain in their current order, with the line start first.
    order = np.argsort(vertex_chains, kind="stable")
    lines = linestrings(
        node_coords[vertex_nodes[order]],
        indices=vertex_chains[order],
    )

    if len(lines) == 1:
        return lines[0]

    return MultiLineString(lines.tolist())


def centerline(
    geom: Polygon | MultiPolygon,
    *,
    simplify_tolerance: float = 0.5,
    prune_branches_shorter_than: float | Literal["auto"] = "auto",
    segmentize_by: float | Literal["auto"] = "auto",
    merge_vertices_closer_than: float = 0.0,
) -> LineString | MultiLineString:
    """Return centerline of a (Multi)Polygon.

    Args:
    ----
        geom: Polygon to build centerline of.
        simplify_tolerance: Douglas-Peucker simplification tolerance for
            centerline post-processing.
        prune_branches_shorter_than: Remove branches from the generated
            centerline shorter than this. If `auto`, use estimated average width of
            the polygon.
        segmentize_by: Input geometry will be segmentized by this amount.
            Generally gives a more accurate result but makes the computing more
            expensive. If `auto`, use estimated average width of the polygon.
        merge_vertices_closer_than: If above zero, repeated vertexes within
            this tolerance will be removed.

    Returns:
    -------
        Generated centerline as a LineString or MultiLineString. May be
        empty if centerline could not be formed.

    """
    if geom.is_empty:
        return LineString()

    if merge_vertices_closer_than > 0:
        geom = remove_repeated_points(geom, merge_vertices_closer_than)

    # Estimate polygon average width by modeling the polygon as a buffered line
    # ref: https://gis.stackexchange.com/a/20282
    quarter_perimeter = geom.length / 4
    average_width = quarter_perimeter - np.sqrt(
        max(quarter_perimeter**2 - geom.area, 0.0)
    )

    if segmentize_by == "auto":
        segmentize_by = average_width

    if segmentize_by > 0:
        geom = segmentize(geom, segmentize_by)

    # Remove duplicate vertices including closing vertices from all polygon rings
    coords = np.unique(get_coordinates(geom), axis=0)

    if len(coords) < 2:  # noqa: PLR2004
        return LineString()

    # Center coordinates on 0, 0 to avoid precision errors with large projected
    # coordinates
    origin = coords.mean(axis=0)
    vertices, ridges = _centerline_voronoi_ridges(coords - origin)
    vertices += origin

    # Remove ridges which have their start or end point outside the input polygon
    inside = contains_xy(geom, vertices[:, 0], vertices[:, 1])
    ridges = ridges[inside[ridges].all(axis=1)]

    if len(ridges) == 0:
        return LineString()

    ridge_start_points = vertices[ridges[:, 0]]
    ridge_end_points = vertices[ridges[:, 1]]
    ridge_lengths = np.hypot(*(ridge_end_points - ridge_start_points).T)

    if prune_branches_shorter_than == "auto":
        prune_branches_shorter_than = average_width

    # Prune dead-end branches shorter than the given or calculated minimum length.
    # If that removes everything, keep only the longest chain.
    keep, chains = filter_short_chains(
        ridges[:, 0],
        ridges[:, 1],
        ridge_lengths,
        prune_branches_shorter_than,
        disconnected_exempt=np.ones(len(ridges), dtype=bool),
        return_chains=True,
    )
    if not keep.any():
        chain_ids, _, _ = label_chains(ridges[:, 0], ridges[:, 1])
        chain_lengths = np.bincount(chain_ids, ridge_lengths)
        keep = chain_ids == chain_lengths.argmax()
        chains = label_chains(ridges[keep, 0], ridges[keep, 1])

    chain_ids, degree, _ = chains
    lines = _chains_to_lines(
        ridges[keep, 0],
        ridges[keep, 1],
        vertices,
        chain_ids,
        degree,
    )
    if simplify_tolerance > 0:
        lines = simplify(lines, simplify_tolerance)

    return normalize(lines)


def get_end_points(lines: np.ndarray) -> np.ndarray:
    """Get the 2D start and end point of each line.

    Returns
    -------
        Array of shape (n, 2), start points in the first column and end points
        in the second.

    """
    return np.stack(
        [force_2d(get_point(lines, 0)), force_2d(get_point(lines, -1))],
        axis=1,
    )


def _extension_turn_angles(
    lines: np.ndarray,
    sides: np.ndarray,
    extension_segments: np.ndarray,
) -> np.ndarray:
    end_segment_starts = get_coordinates(
        get_point(lines, np.where(sides == 0, 1, -2)),
    )
    end_segment_ends = get_coordinates(get_point(lines, np.where(sides == 0, 0, -1)))
    extension_coords = get_coordinates(extension_segments).reshape(-1, 2, 2)

    line_directions = end_segment_ends - end_segment_starts
    extension_directions = extension_coords[:, 1] - extension_coords[:, 0]

    norms = np.hypot(*line_directions.T) * np.hypot(*extension_directions.T)
    cosines = np.ones(len(norms))
    np.divide(
        (line_directions * extension_directions).sum(axis=1),
        norms,
        out=cosines,
        where=norms > 0,
    )

    return np.degrees(np.arccos(np.clip(cosines, -1, 1)))


def extend_lines_to_nearest(  # noqa: PLR0913
    lines: np.ndarray,
    extend_to: BaseGeometry | np.ndarray,
    *,
    extend_start: np.ndarray,
    extend_end: np.ndarray,
    length_tolerance: float = 0.0,
    maximum_turn_angle: float | None = None,
    disallow_non_simple: bool = False,
    end_points: np.ndarray | None = None,
) -> np.ndarray:
    """Extend lines to their nearest points on another geometry.

    If the line is 3D, the new endpoint vertexes inherit the Z coordinate of
    the old endpoint.

    Args:
    ----
        lines: Array of LineStrings.
        extend_to: Geometry to extend to, or an array of geometries in which
            each line finds the nearest geometry.
        extend_start: Boolean array telling which lines to extend from start.
        extend_end: Boolean array telling which lines to extend from end.
        length_tolerance: Extensions longer than this are skipped. If 0, the
            length is unlimited.
        maximum_turn_angle: Extensions which would turn more than this many
            degrees from the direction of the line at the extended end are skipped.
            If None, the angle is unlimited.
        disallow_non_simple: If True, lines which would be non-simple after
            extending are left unextended.
        end_points: 2D array of end points for each input line. If None
            will be computed.

    Returns:
    -------
        Array of extended lines (if extension worked).

    Warns:
    -----
        UserWarning: If a line could not be merged with its extensions or
            would be non-simple when `disallow_non_simple` is True. Such
            lines are left unextended.

    """
    end_points = get_end_points(lines) if end_points is None else end_points

    # Rings can't be extended without self-intersection
    to_extend = (
        np.stack([extend_start, extend_end], axis=1) & ~is_closed(lines)[:, None]
    )

    rows, sides = np.nonzero(to_extend)
    selected_end_points = end_points[rows, sides]

    if isinstance(extend_to, BaseGeometry):
        targets = np.empty(len(selected_end_points), dtype=object)
        targets[:] = extend_to
    elif extend_to.ndim == 2:  # noqa: PLR2004
        targets = extend_to[rows, sides]
    elif len(extend_to) == 0 or len(selected_end_points) == 0:
        return lines.copy()
    else:
        targets = extend_to[STRtree(extend_to).nearest(selected_end_points)]

    extension_segments = shortest_line(selected_end_points, targets)

    # Filter out segments which would create a self-intersection or are under
    # the max length
    keep = ~crosses(extension_segments, lines[rows])
    if length_tolerance > 0.0:
        keep &= ~(length(extension_segments) > length_tolerance)
    if maximum_turn_angle is not None:
        keep &= ~(
            _extension_turn_angles(lines[rows], sides, extension_segments)
            > maximum_turn_angle
        )

    rows, sides, extension_segments = rows[keep], sides[keep], extension_segments[keep]

    is_3d = has_z(lines[rows])
    end_z = get_z(get_point(lines[rows[is_3d]], np.where(sides[is_3d] == 0, 0, -1)))
    extension_segments[is_3d] = force_3d(extension_segments[is_3d], end_z)

    extended_rows, group = np.unique(rows, return_inverse=True)

    # Group extension segments with the line they'll extend
    pieces = np.concatenate([extension_segments, lines[extended_rows]])
    owners = np.concatenate([group.ravel(), np.arange(len(extended_rows))])
    order = np.argsort(owners, kind="stable")

    merged = np.asarray(
        line_merge(multilinestrings(pieces[order], indices=owners[order])),
    )

    failed = get_type_id(merged) != 1  # not LineString
    if failed.any():
        warn(
            "Merge result(s) was not a LineString. Keeping the originals.",
            UserWarning,
            stacklevel=2,
        )
        merged[failed] = lines[extended_rows[failed]]

    if disallow_non_simple:
        non_simple = ~is_simple(merged)
        if non_simple.any():
            warn(
                "Extension created non-simple lines. Keeping the originals.",
                UserWarning,
                stacklevel=2,
            )
            merged[non_simple] = lines[extended_rows[non_simple]]

    extended = lines.copy()
    extended[extended_rows] = merged

    return extended


def snap_to_grid(
    geoms: np.ndarray,
    grid_size: float,
    mode: Literal["postgis", "postgis_pre_3_6", "geos"] = "geos",
) -> np.ndarray:
    """Snaps vertices to a grid of given precision.

    Has two modes, `postgis` and `geos`. The postgis option replicates the
    rounding behaviour of `ST_SnapToGrid` where as `geos` uses `set_precision`
    for rounding. However as opposed to plain `set_precision` Z coordinates if
    present are also rounded.

    Args:
    ----
        geoms: Geometries to snap.
        grid_size: Size of grid to snap to. For example if 1 coordinates will be snapped
            to 1 meter precision, 0.1 to desimeter etc.
        mode: Determines snapping behavior.

    Returns:
    -------
        Snapped geometries.

    """
    if grid_size <= 0:
        msg = "grid_size must be > 0."
        raise ValueError(msg)

    if mode == "geos":
        out = set_precision(geoms, grid_size)

        # set_precision() does not modify z coordinates. modify them "manually"
        # by "faking" them as x coordinates to replicate the same rounding
        # behavior

        coords = get_coordinates(out, include_z=True)
        has_z = ~np.isnan(coords[:, 2])

        if np.any(has_z):
            coords[has_z, 2] = get_x(
                set_precision(points(coords[has_z, 2], 0.0), grid_size)
            )

        return set_coordinates(out, coords + 0.0)

    coords = get_coordinates(geoms, include_z=True)
    if mode == "postgis":
        # PostGIS >= 3.6 rounds x and y differently when grid_size is < 1
        step = 1 / grid_size if grid_size < 1 else grid_size

        if abs(step - np.rint(step)) < 1e-6:  # noqa: PLR2004
            step = float(np.rint(step))
        if grid_size < 1:
            coords[:, :2] = np.rint(coords[:, :2] * step) / step
        else:
            coords[:, :2] = np.rint(coords[:, :2] / step) * step

        coords[:, 2] = np.rint(coords[:, 2] / grid_size) * grid_size
    else:
        coords = np.rint(coords / grid_size) * grid_size

    # To match postgis behavior exactly do + 0.0 (grid origin). This also
    # changes -0.0 values to 0.0
    snapped = set_coordinates(geoms, coords + 0.0)

    # To match postgis remove repeated points.
    # This may cause lines and rings to collapse, remove those parts.
    xy, geom_indices = get_coordinates(snapped, return_index=True)
    repeated = np.all(xy[1:] == xy[:-1], axis=1) & (
        geom_indices[1:] == geom_indices[:-1]
    )
    result = snapped.copy()
    for geom_index in np.unique(geom_indices[1:][repeated]):
        result[geom_index] = _remove_collapsed_parts(snapped[geom_index])

    return result


def fill_gaps(
    geoms: np.ndarray,
    priority: np.ndarray | None = None,
    gap_width: float | None = None,
    gap_area: float | None = None,
    *,
    require_both: bool = False,
) -> np.ndarray:
    """In a set of polygons, fill gaps between them by merging into adjacent polygons.

    The input polygons have to form a valid coverage (such as the output of
    shapely.coverage_clean) i.e., there should be no overlaps between the
    polygons and where polygons touch they should share vertexes.

    shapely.coverage_clean already can fill gaps, but it does not support
    determining a priority on to which polygons gaps are merged; this is the
    main reason for this function.

    A gap is an area which is either enclosed by at least two polygons or the
    area between a polygon A and a polygon B inside A's hole. Holes inside a single
    polygon which do not contain other polygons are not considered gaps.

    Only gaps which meet the `gap_width` and/or `gap_area` criteria are filled. If
    `require_both` is True, both criteria have to be met.

    Gaps are merged into an adjacent polygon. Which polygon is chosen to be merged into
    can be controlled by `priority`; the polygon with the lowest value is chosen. In
    case of ties, or if `priority` is None, the largest polygon is chosen.

    Args:
    ----
        geoms: Array of polygons.
        priority: Priority of each polygon, lower values are preferred. If
            None, all polygons have the same priority.
        gap_width: Maximum width of the gaps to merge. If None, width is
            not used.
        gap_area: Maximum area of the gaps to merge. If None, area is not
            used.
        require_both: If True, a gap is merged only if it satisfies both
            `gap_width` and `gap_area`. Has no effect unless both are given.

    Returns:
    -------
        Array of polygons with the gaps merged.

    Raises:
    ------
        ValueError: If neither `gap_width` nor `gap_area` is given.

    """
    if gap_width is None and gap_area is None:
        msg = "Either gap_width or gap_area must be given"
        raise ValueError(msg)

    result = geoms.copy()

    if len(geoms) == 0:
        return result

    if priority is None:
        priority = np.zeros(len(geoms))

    gaps = _find_mergeable_gaps(geoms, gap_width, gap_area, require_both)

    if len(gaps) == 0:
        return result

    gap_indices, polygon_indices = STRtree(geoms).query(gaps, predicate="intersects")

    shares_border = (
        in_parallel(gaps[gap_indices])
        # ****1**** = two boundaries share at least one segment
        .relate_pattern(geoms[polygon_indices], "****1****")
        .resolve_numpy()
    )

    gap_indices = gap_indices[shares_border]
    polygon_indices = polygon_indices[shares_border]

    # Group by gap, then sort first by priority, then area (negate so larger
    # area is preferred)
    order = np.lexsort(
        (-area(geoms[polygon_indices]), priority[polygon_indices], gap_indices)
    )

    gap_indices = gap_indices[order]
    polygon_indices = polygon_indices[order]

    # The first row of each gap group contains the best neighbor.
    # At this point some gaps only have one neighbor, i.e. they are holes
    # inside a single polygon. Filter out.
    _, first_rows, neighbor_counts = np.unique(
        gap_indices,
        return_index=True,
        return_counts=True,
    )
    merged_rows = first_rows[neighbor_counts > 1]

    receiving_polygons = polygon_indices[merged_rows]
    merged_gaps = gaps[gap_indices[merged_rows]]

    # A polygon can receive multiple gaps. Sort by receiver so gaps going to
    # the same polygon are next to each other.
    receiver_order = np.argsort(receiving_polygons, kind="stable")
    receivers, receiver_indices = np.unique(
        receiving_polygons[receiver_order], return_inverse=True
    )

    gap_groups = multipolygons(merged_gaps[receiver_order], indices=receiver_indices)
    result[receivers] = coverage_union_all(
        np.stack([geoms[receivers], gap_groups]), axis=0
    )

    return result


def _find_mergeable_gaps(
    geoms: np.ndarray,
    gap_width: float | None,
    gap_area: float | None,
    require_both: bool,  # noqa: FBT001
) -> np.ndarray:
    union_parts = get_parts(coverage_union_all(geoms))
    rings, part_indices = get_rings(union_parts, return_index=True)

    is_exterior = np.concatenate(([True], part_indices[1:] != part_indices[:-1]))

    holes = polygons(rings[~is_exterior])
    filled_parts = polygons(rings[is_exterior])

    # A hole might contain polygons (f.e. recursive lakes and islands). We
    # consider the area between the polygon-in-a-hole and the polygon which has
    # the whole to be a gap as well.
    hole_indices, contained_part_indices = STRtree(filled_parts).query(
        holes, predicate="contains"
    )

    # We can't consider a hole containing other polygons as a gap directly. The
    # holes exist as Polygon objects here. We have to add the polygons inside
    # each hole as a hole to the Polygon representing a hole in the input
    # polygons
    if len(hole_indices) > 0:
        holes_with_parts, group_starts = np.unique(hole_indices, return_index=True)
        contained_parts = union_all_by_group(
            filled_parts, np.split(contained_part_indices, group_starts[1:])
        )
        holes[holes_with_parts] = (
            in_parallel(holes[holes_with_parts])
            .difference(contained_parts)
            .resolve_numpy()
        )

    # In the case a polygon-in-a-hole touches its containing polygon only at
    # one point the difference may produce a multigeometry. Therefore extract
    # parts.
    gaps = get_parts(holes)

    if gap_area is None:
        is_mergeable = np.zeros(len(gaps), dtype=bool)
        undecided = ~is_mergeable
    else:
        is_mergeable = area(gaps) <= gap_area
        undecided = is_mergeable if require_both else ~is_mergeable

    if gap_width is not None:
        # We check the gap width by checking if buffering it inward erodes it
        # completely. Benchmarks with large polygons this approach was found to
        # be faster than maximum_inscribed_circle
        is_mergeable[undecided] = is_empty(
            in_parallel(gaps[undecided])
            .buffer(-gap_width / 2, resolution=8)
            .resolve_numpy()
        )

    return gaps[is_mergeable]


def _remove_collapsed_parts(geom: BaseGeometry) -> BaseGeometry:
    if geom.is_empty:
        return geom

    if isinstance(geom, LineString):
        coords = get_coordinates(geom, include_z=geom.has_z)
        is_repeated = np.all(coords[1:] == coords[:-1], axis=1)
        coords = np.delete(coords, np.flatnonzero(is_repeated) + 1, axis=0)
        min_points = 4 if isinstance(geom, LinearRing) else 2
        return type(geom)(coords if len(coords) >= min_points else None)

    if isinstance(geom, Polygon):
        shell, *holes = [
            _remove_collapsed_parts(ring) for ring in [geom.exterior, *geom.interiors]
        ]
        if shell.is_empty:
            return Polygon()
        return Polygon(shell, [hole for hole in holes if not hole.is_empty])  # ty: ignore[invalid-argument-type]

    if isinstance(geom, BaseMultipartGeometry):
        parts = [_remove_collapsed_parts(part) for part in geom.geoms]
        return type(geom)([part for part in parts if not part.is_empty])  # ty: ignore[too-many-positional-arguments]

    return geom
