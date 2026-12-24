"""Bounded concurrency with results in input order."""

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")

DEFAULT_MAX_WORKERS = 4


def map_ordered(fn: Callable[[T], R], items: Iterable[T], max_workers: int) -> list[R]:
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")
    items = list(items)
    if max_workers == 1 or len(items) < 2:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(fn, items))
