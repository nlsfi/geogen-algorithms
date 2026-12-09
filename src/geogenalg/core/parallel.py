#  Copyright (c) 2025 National Land Survey of Finland (Maanmittauslaitos)
#
#  This file is part of geogen-algorithms.
#
#  SPDX-License-Identifier: MIT

from __future__ import annotations

import atexit
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, Any, Literal
from warnings import warn

import numpy as np
from geopandas import GeoSeries
from geopandas.array import GeometryArray
from pandas import Index, RangeIndex, Series
from shapely import (
    BufferCapStyle,
    BufferJoinStyle,
    STRtree,
    buffer,
    clip_by_rect,
    convex_hull,
    difference,
    intersection,
    relate_pattern,
    symmetric_difference,
    union_all,
    within,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pyproj import CRS
    from shapely.geometry.base import BaseGeometry

GEOGENALG_WORKER_COUNT_ENV_VAR = "GEOGENALG_NUM_WORKERS"

_MIN_GEOMS_PER_QUERY_WORKER = 100


class _ThreadManager:
    """Private singleton class for managing a thread pool executor."""

    def __init__(self) -> None:
        self._num_workers: int | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._mutex = threading.Lock()

        atexit.register(self.shutdown)

    def get_worker_count(self) -> int:
        # Prefer explicitly set number
        if self._num_workers is not None:
            return self._num_workers

        # Env variable as a first fallback
        if (env_variable := os.getenv(GEOGENALG_WORKER_COUNT_ENV_VAR)) is not None:
            try:
                as_int = int(env_variable)
                if as_int > 0:
                    return as_int
                warn(
                    f"{GEOGENALG_WORKER_COUNT_ENV_VAR} must be > 0. Using default.",
                    UserWarning,
                    stacklevel=3,
                )
            except ValueError:
                warn(
                    f"{GEOGENALG_WORKER_COUNT_ENV_VAR} could not be parsed as an "
                    "integer. Using default.",
                    UserWarning,
                    stacklevel=3,
                )
        # No explicit setting or env variable -> try to use number of cores

        # Only in >= Python 3.13
        if hasattr(os, "process_cpu_count") and (count := os.process_cpu_count()):
            return count

        # For Python 3.12 (UNIX only)
        if hasattr(os, "sched_getaffinity"):
            try:
                return len(os.sched_getaffinity(0))
            except OSError:
                pass

        return os.cpu_count() or 1

    @property
    def executor(self) -> ThreadPoolExecutor:
        with self._mutex:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=self.get_worker_count())

            return self._executor

    @property
    def num_workers(self) -> int:
        return self.get_worker_count()

    @num_workers.setter
    def num_workers(self, value: int | None) -> None:
        if value is not None and value < 1:
            msg = "Value must be >= 1."
            raise ValueError(msg)

        with self._mutex:
            self._num_workers = value

            if self._executor is not None:
                self._executor.shutdown(wait=False)
                self._executor = ThreadPoolExecutor(max_workers=self.get_worker_count())

    def shutdown(self) -> None:
        with self._mutex:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None


_THREAD_MANAGER = _ThreadManager()


def num_workers() -> int:
    """Return number of workers."""
    return _THREAD_MANAGER.num_workers


def set_num_workers(value: int | None) -> None:
    """Set number of workers and reconfigure thread pool."""
    _THREAD_MANAGER.num_workers = value


def get_threadpool_executor() -> ThreadPoolExecutor:
    """Get thread pool executor."""
    return _THREAD_MANAGER.executor


def shutdown_threadpool_executor() -> None:
    """Manually shutdown thread pool executor."""
    _THREAD_MANAGER.shutdown()


def _get_chunk_slices(value_count: int, chunk_count: int) -> list[slice]:
    chunk_size, remainder = divmod(value_count, chunk_count)
    stops = [i * chunk_size + min(i, remainder) for i in range(chunk_count + 1)]
    return [slice(stops[i], stops[i + 1]) for i in range(chunk_count)]


def _process_arg(
    value: object,
    _slice: slice,
    total_geom_count: int,
) -> slice | object:
    if isinstance(value, np.ndarray) and len(value) == total_geom_count:
        return value[_slice]

    if isinstance(value, Series) and len(value) == total_geom_count:
        return value.iloc[_slice]

    return value


def _process_geometry_array(
    geoms: np.ndarray,
    geom_function: Callable[..., Any],
    *args: object,
    executor: ThreadPoolExecutor | None = None,
    **kwargs: object,
) -> np.ndarray:
    geom_count = len(geoms)
    if geom_count == 0:
        return np.array([], dtype="object")

    workers = min(num_workers(), geom_count)
    if workers <= 1:
        return np.asarray(geom_function(geoms, *args, **kwargs))

    def worker(_slice: slice) -> np.ndarray:
        worker_args = [_process_arg(arg, _slice, geom_count) for arg in args]
        worker_kwargs = {
            key: _process_arg(value, _slice, geom_count)
            for key, value in kwargs.items()
        }
        return np.asarray(
            geom_function(geoms[_slice], *worker_args, **worker_kwargs),
        )

    pool = executor or get_threadpool_executor()
    return np.concatenate(
        list(pool.map(worker, _get_chunk_slices(geom_count, workers))),
    )


class ParallelGeometryProcess:
    """Convenience class to allow chaining geometry operations.

    All operations are are executed in parallel (depending on the number of
    workers configured.)

    Objects are intended to be instantiated with the in_parallel() function.
    """

    def __init__(
        self,
        data: np.ndarray,
        index: Index,
        crs: str | int | tuple[str, str] | list[str] | CRS | None,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        """Initialize object."""
        self._data = data
        self._index = index
        self._crs = crs
        self._executor = executor

    def _run(
        self,
        func: Callable[..., Any],
        *args: object,
        **kwargs: object,
    ) -> ParallelGeometryProcess:
        """Run geometry processing function in parallel."""
        processed_args = [
            a.to_numpy() if isinstance(a, (Series, GeoSeries)) else a for a in args
        ]

        processed_kwargs = {
            k: (v.to_numpy() if isinstance(v, (Series, GeoSeries)) else v)
            for k, v in kwargs.items()
        }

        result = _process_geometry_array(
            self._data,
            func,
            *processed_args,
            executor=self._executor,
            **processed_kwargs,
        )

        return ParallelGeometryProcess(
            result,
            self._index,
            self._crs,
            self._executor,
        )

    def buffer(  # noqa: PLR0913
        self,
        distance: float | np.ndarray | Series,
        resolution: int = 16,
        cap_style: BufferCapStyle | Literal["round", "square", "flat"] = "round",
        join_style: BufferJoinStyle | Literal["round", "mitre", "bevel"] = "round",
        mitre_limit: float = 5.0,
        *,
        single_sided: bool = False,
    ) -> ParallelGeometryProcess:
        """Run shapely buffer in parallel."""
        return self._run(
            buffer,
            distance,
            quad_segs=resolution,
            cap_style=cap_style,
            join_style=join_style,
            mitre_limit=mitre_limit,
            single_sided=single_sided,
        )

    def intersection(
        self,
        other: BaseGeometry | np.ndarray | GeoSeries,
        grid_size: float | None = None,
    ) -> ParallelGeometryProcess:
        """Run shapely intersection in parallel."""
        return self._run(intersection, other, grid_size=grid_size)

    def difference(
        self,
        other: BaseGeometry | np.ndarray | GeoSeries,
        grid_size: float | None = None,
    ) -> ParallelGeometryProcess:
        """Run shapely difference in parallel."""
        return self._run(difference, other, grid_size=grid_size)

    def symmetric_difference(
        self,
        other: BaseGeometry | np.ndarray | GeoSeries,
        grid_size: float | None = None,
    ) -> ParallelGeometryProcess:
        """Run shapely symmetric difference in parallel."""
        return self._run(symmetric_difference, other, grid_size=grid_size)

    def convex_hull(self) -> ParallelGeometryProcess:
        """Run shapely convex_hull in parallel."""
        return self._run(convex_hull)

    def within(
        self,
        other: BaseGeometry | np.ndarray | GeoSeries,
    ) -> ParallelGeometryProcess:
        """Run shapely within in parallel."""
        return self._run(within, other)

    def relate_pattern(
        self,
        other: BaseGeometry | np.ndarray | GeoSeries,
        pattern: str,
    ) -> ParallelGeometryProcess:
        """Run shapely relate_pattern in parallel."""
        return self._run(relate_pattern, other, pattern)

    def clip_by_rect(
        self,
        xmin: float | np.ndarray | Series,
        ymin: float | np.ndarray | Series,
        xmax: float | np.ndarray | Series,
        ymax: float | np.ndarray | Series,
    ) -> ParallelGeometryProcess:
        """Run shapely clip_by_rect in parallel."""
        return self._run(
            np.vectorize(clip_by_rect, otypes=[object]),
            xmin,
            ymin,
            xmax,
            ymax,
        )

    def centerline(
        self,
        *,
        simplify_tolerance: float = 0.5,
        prune_branches_shorter_than: float | Literal["auto"] = "auto",
        segmentize_by: float | Literal["auto"] = "auto",
        merge_vertices_closer_than: float = 0.0,
    ) -> ParallelGeometryProcess:
        """Run geogenalg.core.geometry.centerline in parallel."""
        # Imported here because core.geometry itself imports from this module.
        from geogenalg.core.geometry import centerline  # noqa: PLC0415

        return self._run(
            np.vectorize(
                partial(
                    centerline,
                    simplify_tolerance=simplify_tolerance,
                    prune_branches_shorter_than=prune_branches_shorter_than,
                    segmentize_by=segmentize_by,
                    merge_vertices_closer_than=merge_vertices_closer_than,
                ),
                otypes=[object],
            ),
        )

    def resolve_numpy(self) -> np.ndarray:
        """Return the underlying NumPy array without copying."""
        return self._data

    def resolve_series(self) -> Series:
        """Turn to series."""
        return Series(self._data, index=self._index)

    def resolve_geoseries(self) -> GeoSeries:
        """Turn to geoseries."""
        return GeoSeries(
            GeometryArray(self._data, crs=self._crs),
            index=self._index,
        )


def union_all_by_row(
    geoms: np.ndarray,
    executor: ThreadPoolExecutor | None = None,
) -> np.ndarray:
    """Read a 2D geometry array and union all geometries in a row.

    Processing is done in chunks, and in parallel.
    """
    return _process_geometry_array(geoms, union_all, axis=1, executor=executor)


def union_all_by_group(
    geoms: np.ndarray,
    groups: Sequence[np.ndarray],
    executor: ThreadPoolExecutor | None = None,
) -> np.ndarray:
    """Union geometries in a group in parallel."""
    group_array = np.empty(len(groups), dtype=object)
    group_array[:] = list(groups)

    def union_groups(chunk: np.ndarray) -> np.ndarray:
        unions = np.empty(len(chunk), dtype=object)
        unions[:] = [union_all(geoms[positions]) for positions in chunk]
        return unions

    return _process_geometry_array(group_array, union_groups, executor=executor)


def query_tree(
    tree: STRtree | GeoSeries | np.ndarray,
    geoms: GeoSeries | np.ndarray,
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
        "dwithin",
    ]
    | None = None,
    distance: float | np.ndarray | None = None,
    executor: ThreadPoolExecutor | None = None,
) -> np.ndarray:
    """Run STRtree query in parallel."""
    if not isinstance(tree, STRtree):
        tree = STRtree(tree)

    if isinstance(geoms, GeoSeries):
        geoms = geoms.to_numpy()

    geom_count = len(geoms)

    def worker(_slice: slice) -> np.ndarray:
        query_ids, tree_ids = tree.query(  # ty: ignore[no-matching-overload]
            geoms[_slice],
            predicate=predicate,
            distance=_process_arg(distance, _slice, geom_count),
        )

        return np.stack([query_ids + _slice.start, tree_ids])

    workers = min(num_workers(), geom_count // _MIN_GEOMS_PER_QUERY_WORKER)
    if workers <= 1:
        return tree.query(  # ty: ignore[no-matching-overload]
            geoms,
            predicate=predicate,
            distance=distance,
        )

    pool = executor or get_threadpool_executor()
    return np.concatenate(
        list(pool.map(worker, _get_chunk_slices(geom_count, workers))),
        axis=1,
    )


def in_parallel(
    geoms: GeoSeries | np.ndarray,
    executor: ThreadPoolExecutor | None = None,
) -> ParallelGeometryProcess:
    """Create geometry process object from GeoSeries or array of geometries."""
    if isinstance(geoms, GeoSeries):
        return ParallelGeometryProcess(
            data=geoms.to_numpy(),
            index=geoms.index,
            crs=geoms.crs,
            executor=executor,
        )

    return ParallelGeometryProcess(
        data=geoms,
        index=RangeIndex(len(geoms)),
        crs=None,
        executor=executor,
    )
