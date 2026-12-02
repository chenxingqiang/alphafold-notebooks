"""What has to exist before structure preprocessing can run.

Protenix does not turn a bare ``.cif`` into training features by itself.
``DataPipeline`` imports torch, biotite, and RDKit, and it loads the CCD from
``$PROTENIX_ROOT_DIR/common``. The released training cache, including
bioassemblies and the pre-2021-09-30 index, comes from
``scripts/database/download_protenix_data.sh --full``. That download is about
1.5 TB and is not started here.

Use data version ``2024.05.22`` with ``protenix_base_default_v1.0.0``.
Version ``2026.01.01`` belongs to the 2025-06-30 data refresh.
"""

from __future__ import annotations

import csv
import gzip
import importlib
from dataclasses import dataclass
from pathlib import Path

from training.data.manifest import ManifestError, SampleRecord
from training.data.preprocess import SCRIPT, index_row_to_record

PYTHON_MODULES = (
    "torch",
    "biotite",
    "numpy",
    "pandas",
    "rdkit",
    "joblib",
    "tqdm",
    "networkx",
)
CCD_FILES = (
    "common/components.cif",
    "common/components.cif.rdkit_mol.pkl",
)
CLUSTER_FILE = "common/clusters-by-entity-40.txt"
BIOASSEMBLY_DIR = "mmcif_bioassembly"
BASELINE_INDEX = (
    "indices/weightedPDB_indices_before_2021-09-30_wo_posebusters_resolution_below_9.csv.gz"
)
BASELINE_DATA_VERSION = "2024.05.22"
DOWNLOAD_SCRIPT = Path("scripts/database/download_protenix_data.sh")


@dataclass(frozen=True)
class PreprocessReadiness:
    data_root: str | None
    missing_python_modules: tuple[str, ...]
    missing_files: tuple[str, ...]
    missing_checkout: tuple[str, ...]
    download_argv: tuple[str, ...]
    baseline_index: str

    @property
    def can_preprocess_new_cif(self) -> bool:
        """True when a new mmCIF can be parsed. The 1.5 TB cache is separate."""
        return (
            not self.missing_python_modules
            and not self.missing_checkout
            and set(CCD_FILES).isdisjoint(self.missing_files)
        )

    @property
    def has_baseline_training_cache(self) -> bool:
        cache = {BIOASSEMBLY_DIR, BASELINE_INDEX}
        return self.data_root is not None and cache.isdisjoint(self.missing_files)


@dataclass(frozen=True)
class IndexRead:
    records: tuple[SampleRecord, ...]
    skipped: tuple[str, ...]


def inspect_preprocessing(checkout: Path, data_root: Path | None) -> PreprocessReadiness:
    """Report missing interpreter modules and data-root files. Do not download them."""
    script = checkout / SCRIPT
    missing_checkout = () if script.is_file() else (str(SCRIPT),)
    required = (*CCD_FILES, CLUSTER_FILE, BIOASSEMBLY_DIR, BASELINE_INDEX)
    if data_root is None:
        missing_files = required
    else:
        missing_files = tuple(
            relative for relative in required if not _usable(data_root / relative, relative)
        )
    return PreprocessReadiness(
        data_root=None if data_root is None else str(data_root),
        missing_python_modules=_missing_modules(),
        missing_files=missing_files,
        missing_checkout=missing_checkout,
        download_argv=(
            "bash",
            str(checkout / DOWNLOAD_SCRIPT),
            "--full",
            "--version",
            BASELINE_DATA_VERSION,
        ),
        baseline_index=BASELINE_INDEX,
    )


def read_index_table(
    path: Path,
    *,
    dataset_version: str,
    license_id: str,
    structure_dir: Path,
    source_type: str = "experimental",
    teacher_model: str | None = None,
    teacher_version: str | None = None,
    teacher_confidence: float | None = None,
    limit: int | None = None,
) -> IndexRead:
    """Read a Protenix indices CSV, including the gzipped released file.

    A non-positive ``limit`` returns no rows. A row that fails the manifest
    contract is skipped and named in ``skipped``; later rows are still read.
    """
    if limit is not None and limit <= 0:
        return IndexRead((), ())
    opener = gzip.open if path.suffix == ".gz" else open
    records: list[SampleRecord] = []
    skipped: list[str] = []
    with opener(path, "rt", newline="") as handle:
        for line_number, row in enumerate(csv.DictReader(handle), start=2):
            try:
                pdb_id = row["pdb_id"]
            except KeyError as exc:
                raise ManifestError("index row missing ['pdb_id']") from exc
            try:
                records.append(
                    index_row_to_record(
                        row,
                        dataset_version=dataset_version,
                        license_id=license_id,
                        structure_path=str(structure_dir / f"{pdb_id}.cif"),
                        source_type=source_type,
                        teacher_model=teacher_model,
                        teacher_version=teacher_version,
                        teacher_confidence=teacher_confidence,
                    )
                )
            except ManifestError as exc:
                skipped.append(f"line {line_number}: {exc}")
                continue
            if limit is not None and len(records) >= limit:
                break
    return IndexRead(tuple(records), tuple(skipped))


def _missing_modules() -> tuple[str, ...]:
    missing: list[str] = []
    for name in PYTHON_MODULES:
        try:
            importlib.import_module(name)
        except Exception:
            missing.append(name)
    return tuple(missing)


def _usable(path: Path, relative: str) -> bool:
    if path.is_symlink():
        return False
    if relative == BIOASSEMBLY_DIR:
        if not path.is_dir():
            return False
        return next(path.iterdir(), None) is not None
    return path.is_file() and path.stat().st_size > 0
