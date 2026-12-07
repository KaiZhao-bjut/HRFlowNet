"""Validated preparation configuration; paths are relative to the JSON file."""
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class PreparationConfig:
    input: Path
    templates: Path
    output: Path
    smiles_column: str = "SMILES"
    id_column: str = "mol_id"
    limit: int | None = None
    seed: int = 42
    workers: int = 4
    max_cluster_size: int = 1500
    kmeans_sample: int | None = None
    kmeans_iterations: int = 10
    cluster_threads: int = 1
    cluster_representation: str = "mean"
    cluster_method: str = "bisecting_kmeans"
    deduplicate_smiles: bool = False
    allow_disconnected: bool = True
    keep_work: bool = False

    def validate(self):
        from molgen.data.preparation.strategies import validate_method
        validate_method(self.cluster_method)
        for name in ("workers", "max_cluster_size", "kmeans_iterations", "cluster_threads"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} 必须为正整数")
        for name, minimum in (("limit", 1), ("kmeans_sample", 2)):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < minimum):
                raise ValueError(f"{name} 必须 >= {minimum} 或 null")
        if type(self.seed) is not int or not 0 <= self.seed < 2**31:
            raise ValueError("seed 必须为 [0, 2**31) 整数")
        for name in ("deduplicate_smiles", "allow_disconnected", "keep_work"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} 必须为 JSON 布尔值")
        if not self.smiles_column or not self.id_column:
            raise ValueError("输入列名不能为空")
        if self.cluster_representation not in {"mean", "medoid"}:
            raise ValueError("cluster_representation 必须为 mean 或 medoid")
        if not self.input.is_file() or not self.templates.is_file():
            raise ValueError("输入 BB 或模板文件不存在")
        if self.input.suffix.lower() not in {".csv", ".sdf"}:
            raise ValueError("输入只支持 CSV/SDF")
        if self.output.exists():
            raise FileExistsError(f"不覆盖已有数据目录: {self.output}")
        return self

    def to_dict(self):
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}


def load_config(path, *, validate=True):
    path = Path(path).expanduser().resolve()
    from molgen.config import read_json
    raw = read_json(path)
    for key in ("input", "templates", "output"):
        raw[key] = (path.parent / Path(raw[key]).expanduser()).resolve()
    config = PreparationConfig(**raw)
    return config.validate() if validate else config
