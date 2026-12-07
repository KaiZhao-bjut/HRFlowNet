"""Clustering extension contract: (rows, features, config, stats) -> row groups.

Groups must partition the supplied role rows exactly once, contain no empty
group, and respect max_cluster_size. Publication validates the full partition.
Custom algorithms are trusted Python callables, explicitly selected by the user.
"""
import importlib
import inspect
import re
from molgen.common.io import sha256_file


def validate_method(value):
    if value != "bisecting_kmeans" and (not isinstance(value, str) or not re.fullmatch(
            r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", value)):
        raise ValueError("cluster_method must be bisecting_kmeans or package.module:function")


def resolve_method(value):
    validate_method(value)
    if value == "bisecting_kmeans":
        from molgen.data.preparation.clusters import split_role
        return split_role
    module, name = value.split(":")
    method = getattr(importlib.import_module(module), name)
    if not callable(method):
        raise ValueError("Clustering extension is not callable")
    return method


def method_identity(method):
    path = inspect.getsourcefile(method)
    return dict(callable=method.__module__+":"+method.__name__,
                source_sha256=sha256_file(path) if path else None)
