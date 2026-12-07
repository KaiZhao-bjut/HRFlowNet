"""Versioned, relocatable data bundle. Paths never depend on the working directory."""
import json
from pathlib import Path
from molgen.common.io import sha256_file

SCHEMA_VERSION = 4
STORAGE_FORMAT = "csr-v1"
FILES = {
    "mol_csv": "molecules/index.csv",
    "mol_npy": "molecules/features.npy",
    "role_json": "reactions/roles.json",
    "template_txt": "reactions/templates.txt",
    "role_mask_npy": "reactions/role_mask.npy",
    "structure_csv": "clusters/assignments.csv",
    "cluster_feat_csv": "clusters/index.csv",
    "cluster_feat_npy": "clusters/features.npy",
    "scaler": "molecules/scaler.json",
    "role_assignments": "reactions/assignments.csv",
    "filter_stats": "molecules/filter_stats.json",
    "aliases": "molecules/aliases.csv",
    "validation": "validation.json",
    "cluster_offsets": "indices/cluster_offsets.npy",
    "cluster_rows": "indices/cluster_rows.npy",
}


def load_bundle(root, verify_hashes=True):
    root = Path(root).expanduser().resolve()
    if ".building-" in root.name:
        raise ValueError("尚未发布的构建目录不能用于模型")
    manifest_path = root / "manifest.json"
    with manifest_path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("status") != "complete":
        raise ValueError("数据目录版本不兼容或尚未准备完成，请用 prepare_data.py 重建")
    storage = manifest.get("storage_format")
    if storage != STORAGE_FORMAT:
        raise ValueError("仅支持 csr-v1 数据存储格式，请用 prepare_data.py 重建")
    files = FILES
    if set(manifest.get("files", {})) != set(files):
        raise ValueError("数据清单缺少或多出未定义的文件")
    paths = {}
    for key, relative in files.items():
        entry = manifest["files"][key]
        if entry["path"] != relative:
            raise ValueError(f"非标准数据路径: {key}")
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"数据文件缺失或越界: {path}")
        if path.stat().st_size != entry["size"]:
            raise ValueError(f"文件大小不匹配: {path}")
        if verify_hashes and sha256_file(path) != entry["sha256"]:
            raise ValueError(f"文件校验失败: {path}")
        paths[key] = str(path)
    return manifest, paths
