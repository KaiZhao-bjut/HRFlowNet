"""Ordered, bounded process mapping; no reliance on fork-inherited state."""
from concurrent.futures import ProcessPoolExecutor
from collections import deque
from multiprocessing import get_context


def ordered_map(function, iterable, workers, *, initializer=None, initargs=(), pending_per_worker=32):
    if workers == 1:
        if initializer:
            initializer(*initargs)
        yield from map(function, iterable)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=initializer, initargs=initargs) as pool:
        source = iter(iterable)
        pending = deque()
        for _ in range(workers * pending_per_worker):
            try:
                item = next(source)
            except StopIteration:
                break
            pending.append(pool.submit(function, item))
        while pending:
            yield pending.popleft().result()
            try:
                item = next(source)
            except StopIteration:
                continue
            pending.append(pool.submit(function, item))
