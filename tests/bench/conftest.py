#  Copyright (c) 2025 National Land Survey of Finland (Maanmittauslaitos)
#
#  This file is part of geogen-algorithms.
#
#  SPDX-License-Identifier: MIT


import numpy as np
import pytest
from geopandas import GeoDataFrame, GeoSeries
from shapely import (
    buffer,
    difference,
    get_parts,
    intersection,
    linestrings,
    points,
    union_all,
    voronoi_polygons,
)
from shapely.geometry import LineString, MultiPoint, Point, box


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter,
    exitstatus: int | pytest.ExitCode,
    config: pytest.Config,
):
    passed = terminalreporter.stats.get("passed", []), {"green": True}
    failed = terminalreporter.stats.get("failed", []), {"red": True}

    if not passed[0] and not failed[0]:
        return

    terminalreporter.section(
        "Algorithm Throughput Report",
        sep="-",
        cyan=True,
    )

    for reports, kwargs in (passed, failed):
        for report in reports:
            properties = dict(getattr(report, "user_properties", []))
            if "features_per_sec" in properties:
                test_name = report.nodeid.split("::")[-1]
                tiles = properties.get("tiles")
                tiles = (
                    ""
                    if tiles is None
                    else f"  ({tiles} tile{'' if tiles == '1' else 's'})"
                )
                terminalreporter.write_line(
                    f"{test_name:<40} "
                    f"{properties.get('feature_count', '?'):>9} features "
                    f"{properties.get('mean_duration_s', '?'):>9} s "
                    f"{properties['features_per_sec']:>12} features/sec{tiles}",
                    **kwargs,
                )

    terminalreporter.write_sep("-", cyan=True)


@pytest.fixture
def make_linestring():
    def _factory(vertex_count: int, seed: int = 0) -> LineString:
        rng = np.random.default_rng(seed=seed)

        steps = rng.normal(loc=1.0, scale=0.5, size=(vertex_count, 2))
        coords = np.cumsum(steps, axis=0)

        return LineString(coords)

    return _factory


@pytest.fixture
def make_point_gdf():
    def _factory(
        point_count: int,
        seed: int = 0,
        spacing: float = 2.0,
        has_z: bool = False,
    ) -> GeoDataFrame:
        rng = np.random.default_rng(seed=seed)

        extent = spacing * np.sqrt(point_count)
        coords = rng.uniform(0.0, extent, size=(point_count, 2))

        if has_z:
            z = rng.uniform(10.0, 500.0, size=(point_count, 1))
            coords = np.hstack([coords, z])

        geometries = points(coords)

        return GeoDataFrame(
            {"category": rng.integers(0, 3, size=point_count)},
            geometry=geometries,
            crs="EPSG:3857",
        )

    return _factory


@pytest.fixture
def make_overlapping_polygons():
    def _factory(
        polygon_count: int,
        seed: int = 0,
        spacing: float = 2.0,
    ) -> GeoDataFrame:
        rng = np.random.default_rng(seed=seed)

        extent = spacing * np.sqrt(polygon_count)
        centers = rng.uniform(0.0, extent, size=(polygon_count, 2))
        radii = rng.uniform(0.5, 1.5, size=polygon_count)

        geometries = buffer(points(centers), radii)

        return GeoDataFrame(
            {"category": rng.integers(0, 3, size=polygon_count)},
            geometry=geometries,
            crs="EPSG:3857",
        )

    return _factory


@pytest.fixture
def make_adjacent_polygons_with_boundary_lines():
    def _factory(polygon_count: int) -> tuple[GeoDataFrame, GeoDataFrame]:
        polygons = [box(i, 0, i + 1, 1) for i in range(polygon_count)]
        lines = [
            LineString([(i, 0), (i + 1, 0), (i + 1, 1), (i, 1)])
            for i in range(polygon_count)
        ]

        return (
            GeoDataFrame(geometry=polygons, crs="EPSG:3857"),
            GeoDataFrame(geometry=lines, crs="EPSG:3857"),
        )

    return _factory


@pytest.fixture
def make_polygon_grid():
    def _factory(grid_size: int, vertices_per_edge: int) -> GeoDataFrame:
        return GeoDataFrame(
            geometry=GeoSeries(
                [
                    box(x, y, x + 1, y + 1).segmentize(1 / vertices_per_edge)
                    for x in range(grid_size)
                    for y in range(grid_size)
                ],
                crs="EPSG:3857",
            ),
        )

    return _factory


@pytest.fixture
def make_thin_and_wide_rects():
    def _factory(rect_count: int) -> GeoDataFrame:
        return GeoDataFrame(
            geometry=[
                box(i * 5, 0, i * 5 + 2, 0.1 if i % 2 == 0 else 2)
                for i in range(rect_count)
            ],
            crs="EPSG:3857",
        )

    return _factory


@pytest.fixture
def make_touching_polygons_with_holes():
    def _factory(
        part_count: int,
        gap_count: int,
        vertices_per_gap: int,
        seed: int = 0,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        radius = 1000.0
        quad_segs = vertices_per_gap // 4

        area = Point(0, 0).buffer(radius, quad_segs=quad_segs * gap_count // 4)
        centers = points(rng.uniform(-0.8 * radius, 0.8 * radius, (gap_count, 2)))
        gaps = buffer(centers, radius / 100, quad_segs=quad_segs)
        area = area.difference(union_all(gaps))

        seeds = MultiPoint(rng.uniform(-radius, radius, (part_count, 2)))
        cells = get_parts(voronoi_polygons(seeds, extend_to=area))

        return np.array(
            [part for part in get_parts(intersection(cells, area)) if part.area > 0],
            dtype=object,
        )

    return _factory


@pytest.fixture
def make_line_gdf():
    def _factory(
        line_count: int,
        seed: int = 0,
        vertices_per_line: int = 10,
        spacing: float = 10.0,
    ) -> GeoDataFrame:
        rng = np.random.default_rng(seed=seed)

        extent = spacing * np.sqrt(line_count)
        starts = rng.uniform(0.0, extent, size=(line_count, 1, 2))
        steps = rng.normal(scale=spacing / 4, size=(line_count, vertices_per_line, 2))
        steps[:, 0] = 0.0
        coords = starts + np.cumsum(steps, axis=1)

        return GeoDataFrame(
            geometry=linestrings(coords),
            crs="EPSG:3857",
        )

    return _factory


@pytest.fixture
def make_grid_coverage_with_gaps():
    def _factory(polygon_count: int, seed: int = 0) -> GeoDataFrame:
        rng = np.random.default_rng(seed=seed)
        cell_size = 10.0
        side = int(np.ceil(np.sqrt(polygon_count)))

        column, row = np.divmod(np.arange(polygon_count), side)
        cell_centers = np.column_stack([column + 0.5, row + 0.5]) * cell_size
        cells = buffer(points(cell_centers), cell_size / 2, cap_style="square")

        node_x, node_y = np.meshgrid(np.arange(1, side), np.arange(1, side))
        nodes = np.column_stack([node_x.ravel(), node_y.ravel()]) * cell_size
        half_widths = rng.uniform(0.1, 0.6, size=len(nodes))
        carves = buffer(points(nodes), half_widths, cap_style="square")

        return GeoDataFrame(
            {"category": rng.integers(0, 3, size=polygon_count)},
            geometry=difference(cells, union_all(carves)),
            crs="EPSG:3857",
        )

    return _factory
