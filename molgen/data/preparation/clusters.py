"""Role-local bisecting KMeans; optional training sample and bounded prediction."""
import csv
import sqlite3
import faiss
import numpy as np
from molgen.data.preparation.representatives import representative


def split_role(rows, features, config, stats):
    pending = [rows]
    random = np.random.default_rng(config.seed)
    while pending:
        current = pending.pop()
        if len(current) <= config.max_cluster_size:
            yield current
            continue
        sample = (current if config.kmeans_sample is None or len(current) <= config.kmeans_sample
                  else random.choice(current, config.kmeans_sample, replace=False))
        data = np.asarray(features[sample], dtype=np.float32)
        kmeans = faiss.Kmeans(data.shape[1], 2, niter=config.kmeans_iterations, seed=config.seed, verbose=False)
        # Computational errors are fatal; only a degenerate partition uses a documented fallback.
        kmeans.train(data)
        del data
        labels = np.empty(len(current), dtype=np.int8)
        for start in range(0, len(current), 8192):
            _, result = kmeans.index.search(np.asarray(features[current[start:start + 8192]], dtype=np.float32), 1)
            labels[start:start + 8192] = result[:, 0]
        if np.all(labels == labels[0]):
            stats["degenerate_splits"] += 1
            labels[:len(current) // 2] = 0
            labels[len(current) // 2:] = 1
        # Process label 0 first for stable cluster numbering.
        pending.extend([current[labels == 1], current[labels == 0]])


def build_clusters(config, bundle, membership, role_count):
    from molgen.data.preparation.strategies import resolve_method, method_identity
    splitter = resolve_method(config.cluster_method)
    faiss.omp_set_num_threads(config.cluster_threads)
    features = np.load(bundle / "molecules/features.npy", mmap_mode="r", allow_pickle=False)
    with (bundle / "molecules/index.csv").open(encoding="utf-8", newline="") as stream:
        ids = {int(row["npy_row_idx"]): row["mol_id"] for row in csv.DictReader(stream)}
    db = sqlite3.connect(membership)
    cluster_count, stats = 0, {"degenerate_splits": 0}
    temporary_vectors = bundle / "work/cluster_vectors.float32"
    try:
        with (bundle / "clusters/assignments.csv").open("w", encoding="utf-8", newline="") as assignments, \
                (bundle / "clusters/index.csv").open("w", encoding="utf-8", newline="") as index, temporary_vectors.open("wb") as vector_stream:
            aw, iw = csv.writer(assignments), csv.writer(index)
            aw.writerow(["mol_id", "role_id", "chunk_id"])
            iw.writerow(["row_idx", "role_id", "chunk_id", "size", "medoid_mol_id"])
            for rid in range(role_count):
                rows = np.fromiter((r[0] for r in db.execute("SELECT row_idx FROM members WHERE role=? ORDER BY row_idx", (rid,))), dtype=np.int64)
                if not len(rows):
                    continue
                for chunk, members in enumerate(splitter(rows, features, config, stats)):
                    vector, position = representative(np.asarray(features[members]), config.cluster_representation)
                    mid = ids[int(members[position])] if position is not None else ""
                    iw.writerow([cluster_count, rid, chunk, len(members), mid])
                    aw.writerows((ids[int(i)], rid, chunk) for i in members)
                    vector.tofile(vector_stream)
                    cluster_count += 1
                print(f"role {rid + 1}/{role_count}: {len(rows)} memberships", flush=True)
    finally:
        db.close()
    if not cluster_count:
        raise ValueError("没有生成任何簇")
    matrix = np.lib.format.open_memmap(bundle / "clusters/features.npy", mode="w+", dtype="float32",
                                       shape=(cluster_count, features.shape[1]))
    with temporary_vectors.open("rb") as stream:
        for start in range(0, cluster_count, 8192):
            count = min(8192, cluster_count - start)
            matrix[start:start + count] = np.fromfile(stream, dtype=np.float32, count=count * features.shape[1]).reshape(count, -1)
    matrix.flush()
    del matrix
    temporary_vectors.unlink()
    stats["clusters"] = cluster_count
    stats["method"] = method_identity(splitter)
    return stats
