#  Copyright (c) 2025 National Land Survey of Finland (Maanmittauslaitos)
#
#  This file is part of geogen-algorithms.
#
#  SPDX-License-Identifier: MIT


from collections import Counter
from itertools import pairwise
from typing import ClassVar, cast

import numpy as np
import shapely
from geopandas import GeoDataFrame, GeoSeries
from networkx import (
    Graph,
    NetworkXNoPath,
    dijkstra_predecessor_and_distance,
    single_source_dijkstra,
)
from pandas import Series, concat
from pydantic import Field
from shapely import LineString, MultiLineString, STRtree, union_all
from shapely.geometry.base import BaseGeometry
from shapely.ops import substring

from geogenalg.application import (
    BaseAlgorithm,
    ReferenceDataInformation,
    supports_identity,
)
from geogenalg.continuity import get_end_nodes
from geogenalg.core.geometry import get_contiguous_line_components
from geogenalg.core.parallel import in_parallel
from geogenalg.split import explode_and_hash_id, split_lines_at_junctions


@supports_identity
class GeneralizeRoadNetwork(BaseAlgorithm):
    """Generalizes a network of (smaller) roads against (larger) reference roads.

    This algorithm does the following steps:
    - Splits input roads and reference roads at junctions
    - Finds contiguous road segments
    - Iterates each input road class and it's features in descending length order
    (class at a time, features in order inside the class) and keeps a feature if
    it is long enough outside of all kept buffered road geometries
    - Restores connectivity to those kept roads that were originally connected to
    the reference roads but lost it in the previous step
    - Restores those discarded roads that would cause long detours if they weren't
    kept

    Parameters `length_thresholds`, `discarded_road_cost_factors`, `detour_ratios`
    and `detour_min_lengths` can have as many values as road classes specified in
    `road_class_columns` or less. With many values they are matched to classes
    by their order, and with a smaller number of values compared to the number of
    classes the remaining classes will use the last supplied value.
    """

    buffer_size: float = Field(250.0, ge=0.0)
    """Size used to buffer both input road lines and reference road lines."""
    road_class_columns: tuple[int | str, ...] = ()
    """Columns identifying each source dataset, in descending importance."""
    length_thresholds: tuple[float, ...] = ()
    """The minimum lengths roads need to have outside all buffered roads to be kept.
    Can have one or up to number of road classes values."""
    kept_road_cost_factor: float = Field(1.0, ge=0.0)
    """Cost factor for already kept road segments used to choose connections to restore.
    Cost factor is a multiplier for road length that forms the connection cost."""
    discarded_road_cost_factors: tuple[float, ...] = ()
    """Cost factors for discarded road segments used to choose connections to restore.
    Cost factor is a multiplier for road length that forms the connection cost.
    Can have one or up to number of road classes values."""
    detour_min_lengths: tuple[float, ...] = ()
    """Minimum lengths a detour must add compared to the discarded route.
    Can have one or up to number of road classes values."""
    reference_key: str = "roads"
    """Reference key for a mandatory dataset of (large) reference roads."""

    valid_input_geometry_types: ClassVar = {"LineString"}
    requires_projected_crs: ClassVar = True
    reference_data_schema: ClassVar = {
        "reference_key": ReferenceDataInformation(
            required=True,
            valid_geometry_types={"LineString"},
        ),
    }

    def _execute(
        self,
        data: GeoDataFrame,
        reference_data: dict[str, GeoDataFrame],
    ) -> GeoDataFrame:
        if data.empty:
            return data

        for tuple_parameter in [
            self.length_thresholds,
            self.discarded_road_cost_factors,
            self.detour_min_lengths,
        ]:
            if len(tuple_parameter) == 0:
                msg = f"{tuple_parameter} needs at least one input value!"
                raise ValueError(msg)
            for value in tuple_parameter:
                if value <= 0:
                    msg = f"{tuple_parameter}  must have only positive values!"
                    raise ValueError(msg)

        reference_roads = reference_data[self.reference_key]
        # Some reference roads might not be split where real road junctions exist
        # so they need to be preprocessed
        road_segments, reference_segments = self._split_at_junctions(
            data, reference_roads
        )

        # Order roads by type and length
        last_priority = len(self.road_class_columns)
        priorities = np.full(len(data), last_priority)
        for i, column in enumerate(self.road_class_columns):
            # Assign priority number for rows that have a valid value in the
            # column and have not yet been assigned a priority
            priorities[
                (priorities == last_priority) & data[column].notna().to_numpy()
            ] = i
        road_segments["priority"] = (
            Series(priorities, index=data.index).loc[road_segments["row"]].to_numpy()
        )
        road_ids = self._get_contiguous_road_part_ids(
            data, road_segments, reference_segments
        )
        roads = GeoDataFrame(
            {"road_part_ids": road_ids, "priority": priorities},
            geometry=data.geometry.to_numpy(),
            crs=data.crs,
        ).dissolve(by="road_part_ids", aggfunc={"priority": "min"})
        roads = roads.assign(length=roads.geometry.length).sort_values(
            by=["priority", "length"], ascending=[True, False], kind="stable"
        )

        # Prepare arrays for parameters that vary by road type / priority
        length_thresholds = self._class_values(self.length_thresholds)[
            roads["priority"].to_numpy()
        ]
        cost_factors = self._class_values(
            self.discarded_road_cost_factors,
        )[road_segments["priority"].to_numpy()]

        kept_rows = self._discard_roads_with_buffers(
            data=data,
            roads=roads,
            road_ids=road_ids,
            reference_roads=reference_roads,
            length_thresholds=length_thresholds,
        )

        kept_segments = self._restore_connectivity_to_reference_roads(
            data=data,
            road_segments=road_segments,
            reference_segments=reference_segments,
            seed_rows=kept_rows,
            cost_factors=cost_factors,
        )

        kept_segments |= self._restore_shortcuts_for_long_detours(
            road_segments=road_segments,
            reference_segments=reference_segments,
            kept_segments=kept_segments,
            cost_factors=cost_factors,
        )

        return explode_and_hash_id(
            self._get_kept_road_parts(data, road_segments, kept_segments), "roadnetwork"
        )

    def _class_values(self, values: tuple[float, ...]) -> np.ndarray:
        class_count = len(self.road_class_columns)
        # Values beyond the road classes are dropped. Without road class
        # columns all roads are unranked and use the first value.
        class_values = np.asarray(values[: max(class_count, 1)], dtype=float)

        # Unranked roads have priority len(road_class_columns), so the array
        # has one value more than there are classes
        padding = class_count + 1 - len(class_values)
        return np.pad(class_values, (0, padding), mode="edge")

    def _create_tree_from_buffered(self, gdf: GeoDataFrame) -> STRtree:
        return STRtree(
            in_parallel(gdf.geometry.simplify(1))
            .buffer(self.buffer_size, resolution=4)
            .resolve_numpy()
        )

    @staticmethod
    def _difference_with_nearby(
        geom: BaseGeometry,
        tree: STRtree,
        mask: np.ndarray | None = None,
    ) -> BaseGeometry:
        nearby = tree.query(geom, predicate="intersects")
        if mask is not None:
            nearby = nearby[mask[nearby]]
        if len(nearby) == 0:
            return geom

        return geom.difference(union_all(tree.geometries.take(nearby)))

    @staticmethod
    def _get_line_end_nodes(lines: GeoSeries | Series) -> set[tuple[float, float]]:
        return {node for line in lines for node in get_end_nodes(line)}

    @staticmethod
    def _get_discarded_road_edges(
        start: tuple[float, float],
        end: tuple[float, float],
        predecessors: dict,
        kept_graph: Graph,
    ) -> list[tuple]:
        def path_to_kept(node: tuple[float, float]) -> list:
            path = [node]
            while path[-1] not in kept_graph:
                path.append(predecessors[path[-1]][0])
            return path

        nodes = path_to_kept(start)[::-1] + path_to_kept(end)
        return list(pairwise(nodes))

    @staticmethod
    def _is_reachable_within_limit(
        graph: Graph,
        start: tuple[float, float],
        end: tuple[float, float],
        max_length: float,
    ) -> bool:
        try:
            single_source_dijkstra(
                graph, start, target=end, cutoff=max_length, weight="length"
            )
        except NetworkXNoPath:
            return False
        return True

    @staticmethod
    def _build_cost_graph(segments: GeoDataFrame, cost_factors: np.ndarray) -> Graph:
        geometries = segments.geometry.to_numpy()
        segment_ids = segments.index.to_numpy()
        lengths = shapely.length(geometries)
        costs = lengths * cost_factors

        graph = Graph()
        for i in np.argsort(-costs, kind="stable"):
            u, v = get_end_nodes(geometries[i])
            graph.add_edge(u, v, idx=segment_ids[i], length=lengths[i], cost=costs[i])
        return graph

    @staticmethod
    def _get_kept_road_parts(
        data: GeoDataFrame,
        road_segments: GeoDataFrame,
        kept_segments: set,
    ) -> GeoDataFrame:
        kept = road_segments[road_segments.index.isin(kept_segments)]
        result = data.loc[data.index.isin(kept["row"])].copy()

        kept_counts = kept["row"].value_counts()
        total_counts = road_segments["row"].value_counts().loc[kept_counts.index]
        partial_rows = kept_counts.index[(kept_counts < total_counts).to_numpy()]

        geometries = result.geometry.to_numpy().copy()
        for row, parts in kept[kept["row"].isin(partial_rows)].groupby("row"):
            line = shapely.get_geometry(data.geometry.loc[row], 0)

            intervals = parts[["start", "end"]].sort_values("start").to_numpy()
            pieces: list[LineString] = []
            start, end = intervals[0]
            for part_start, part_end in intervals[1:]:
                if part_start > end:
                    piece = substring(line, float(start), float(end))
                    if isinstance(piece, LineString):
                        pieces.append(piece)
                    start = part_start
                end = part_end
            piece = substring(line, float(start), float(end))
            if isinstance(piece, LineString):
                pieces.append(piece)

            geometries[result.index.get_loc(row)] = (
                pieces[0] if len(pieces) == 1 else MultiLineString(pieces)
            )

        result[result.geometry.name] = GeoSeries(
            geometries, index=result.index, crs=data.crs
        )
        return result

    @classmethod
    def _get_contiguous_road_part_ids(
        cls,
        data: GeoDataFrame,
        road_segments: GeoDataFrame,
        reference_segments: GeoSeries,
    ) -> np.ndarray:
        road_lines = data.geometry.explode(index_parts=False)

        node_degrees = Counter(
            node
            for segment in road_segments.geometry
            for node in get_end_nodes(segment)
        )
        junctions = {node for node, degree in node_degrees.items() if degree > 2}  # noqa: PLR2004
        break_nodes = junctions | cls._get_line_end_nodes(reference_segments)
        break_points = cast(
            "np.ndarray", shapely.points(np.array(list(break_nodes)).reshape(-1, 2))
        )

        road_ids, _ = get_contiguous_line_components(
            road_lines.to_numpy(), precision=3, break_points=break_points
        )
        return road_ids

    def _discard_roads_with_buffers(
        self,
        data: GeoDataFrame,
        roads: GeoDataFrame,
        road_ids: np.ndarray,
        reference_roads: GeoDataFrame,
        length_thresholds: np.ndarray,
    ) -> list:
        reference_roads_tree = self._create_tree_from_buffered(reference_roads)
        roads_parts_outside_reference = np.array(
            [
                self._difference_with_nearby(geom, reference_roads_tree)
                for geom in roads.geometry.to_numpy()
            ],
            dtype=object,
        )
        pass_mask = shapely.length(roads_parts_outside_reference) > length_thresholds
        # Keep only roads and road parts that were long enough outside buffered
        # reference roads for the next steps
        roads = roads.loc[pass_mask]
        roads_parts_outside_reference = roads_parts_outside_reference[pass_mask]
        length_thresholds = length_thresholds[pass_mask]

        # Discard smaller roads in greedy fashion by deciding keep vs.
        # discard one road at a time based on whether they are currently long enough
        # outside all buffered geometries. Tracking keep/discard decision separately as
        # bool list makes it possible to avoid rebuilding the tree
        roads_tree = self._create_tree_from_buffered(roads)
        kept = np.zeros(len(roads), dtype=bool)
        for i, geom in enumerate(roads_parts_outside_reference):
            # Subtract the so far kept other buffered road geometries and keep
            # this one if it is still long enough
            remaining_road = self._difference_with_nearby(geom, roads_tree, kept)
            if remaining_road.length > length_thresholds[i]:
                kept[i] = True

        kept_road_ids = roads.index[kept].tolist()
        return data.index[np.isin(road_ids, kept_road_ids)].tolist()

    def _restore_connectivity_to_reference_roads(
        self,
        data: GeoDataFrame,
        road_segments: GeoDataFrame,
        reference_segments: GeoSeries,
        seed_rows: list,
        cost_factors: np.ndarray,
    ) -> set:
        is_kept = road_segments["row"].isin(seed_rows).to_numpy()
        kept_segments = set(road_segments.index[is_kept])
        if not kept_segments:
            return kept_segments

        cost_factors = np.where(is_kept, self.kept_road_cost_factor, cost_factors)
        graph = self._build_cost_graph(road_segments, cost_factors)

        anchor_nodes = self._get_line_end_nodes(reference_segments) & set(graph.nodes)
        if not anchor_nodes:
            return kept_segments

        # Connect all anchor nodes to one network origin node
        network_origin = "network_origin"
        graph.add_edges_from(
            (network_origin, anchor, {"cost": 0.0}) for anchor in anchor_nodes
        )

        # Compute the cheapest-path predecessor of every node
        predecessors, _ = dijkstra_predecessor_and_distance(
            graph,
            network_origin,
            weight="cost",
        )

        # Walk connecting roads from the ends of kept roads to reference roads.
        # Kept roads that could not be connected are preserved.
        lines = data.geometry.explode(index_parts=False)
        seed_lines = lines[lines.index.isin(seed_rows)]
        visited = set()
        for target_node in self._get_line_end_nodes(seed_lines):
            current = target_node
            while (
                current != network_origin
                and current in predecessors
                and current not in visited
            ):
                visited.add(current)
                previous = predecessors[current][0]
                if previous != network_origin:
                    kept_segments.add(graph[current][previous]["idx"])
                current = previous

        return kept_segments

    def _split_at_junctions(
        self,
        data: GeoDataFrame,
        reference_roads: GeoDataFrame,
    ) -> tuple[GeoDataFrame, GeoSeries]:
        """Split both input and reference roads at junctions."""
        road_lines = data.geometry.explode(index_parts=False)
        if len(road_lines) != len(data):
            msg = "Multipart input geometries are not supported"
            raise ValueError(msg)

        # Because parts are in order along their road, cumulative lengths =
        # positions. Each start is the previous end of the same road.
        road_parts = split_lines_at_junctions(road_lines, reference_roads)
        ends = road_parts.length.groupby(level=0, sort=False).cumsum()
        starts = ends.groupby(level=0, sort=False).shift(fill_value=0.0)
        road_segments = GeoDataFrame(
            {
                "row": road_parts.index,
                "start": starts.to_numpy(),
                "end": ends.to_numpy(),
            },
            geometry=road_parts.to_numpy(),
            crs=data.crs,
        )

        return road_segments, split_lines_at_junctions(reference_roads, road_lines)

    def _restore_shortcuts_for_long_detours(
        self,
        road_segments: GeoDataFrame,
        reference_segments: GeoSeries,
        kept_segments: set,
        cost_factors: np.ndarray,
    ) -> set:
        is_kept = road_segments.index.isin(kept_segments)
        # With cost factor 1 the cost is the length, so the shortest of parallel
        # connections survives. Detours are measured by length only.
        kept_lines = GeoDataFrame(
            geometry=concat(
                [road_segments.geometry[is_kept], reference_segments]
            ).to_numpy(),
            crs=road_segments.crs,
        )
        kept_graph = self._build_cost_graph(kept_lines, np.ones(len(kept_lines)))
        discarded = road_segments[~is_kept]
        discarded_graph = self._build_cost_graph(discarded, cost_factors[~is_kept])
        discarded_edges = list(discarded_graph.edges)

        shared_nodes = [node for node in discarded_graph if node in kept_graph]
        if not shared_nodes:
            return set()

        # Find the cheapest path from each discarded node to the kept network
        network_origin = "network_origin"
        discarded_graph.add_edges_from(
            (network_origin, node, {"cost": 0.0}) for node in shared_nodes
        )
        predecessors, _ = dijkstra_predecessor_and_distance(
            discarded_graph, network_origin, weight="cost"
        )

        detour_min_lengths = self._class_values(self.detour_min_lengths)

        # Collect routes through discarded roads between different kept nodes
        route_candidates = []
        for start, end in discarded_edges:
            if start not in predecessors:
                continue

            route = self._get_discarded_road_edges(start, end, predecessors, kept_graph)
            if route[0][0] == route[-1][1]:
                continue

            edges = [discarded_graph.edges[edge] for edge in route]
            priority = min(road_segments.loc[edge["idx"], "priority"] for edge in edges)
            cost = sum(edge["cost"] for edge in edges)
            route_candidates.append((priority, cost, start, end))

        # Test the most important first, the cheapest first within a priority
        restored_shortcut_segments = set()
        for _, _, start, end in sorted(route_candidates):
            # Find the route again, because parts of it may already be restored
            route = self._get_discarded_road_edges(start, end, predecessors, kept_graph)
            edges = [discarded_graph.edges[edge] for edge in route]
            length = sum(edge["length"] for edge in edges)

            # The route may have become shorter if parts were already restored,
            # so its priority is determined again
            priority = min(road_segments.loc[edge["idx"], "priority"] for edge in edges)
            longest_accepted_detour = detour_min_lengths[priority] + length

            if self._is_reachable_within_limit(
                kept_graph, route[0][0], route[-1][1], longest_accepted_detour
            ):
                continue

            for (u, v), edge in zip(route, edges, strict=True):
                restored_shortcut_segments.add(edge["idx"])
                kept_graph.add_edge(u, v, length=edge["length"])

        return restored_shortcut_segments
