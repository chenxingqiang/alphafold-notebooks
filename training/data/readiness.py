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
import importlib.util
from dataclasses import dataclass
from pathlib import Path

from training.data.preprocess import index_row_to_record
from training.data.manifest import SampleRecord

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
    download_argv: tuple[str, ...]
    baseline_index: str

    @property
    def can_preprocess_new_cif(self) -> bool:
        """True when a new mmCIF can be parsed. The 1.5 TB cache is separate."""
        needed = set(CCD_FILES)
        return not self.missing_python_modules and needed.isdisjoint(self.missing_files)

    @property
    def has_baseline_training_cache(self) -> bool:
        cache = {BIOASSEMBLY_DIR, BASELINE_INDEX}
        return self.data_root is not None and cache.isdisjoint(self.missing_files)


def inspect_preprocessing(checkout: Path, data_root: Path | None) -> PreprocessReadiness:
    """Report missing interpreter modules and data-root files. Do not download them."""
    missing_modules = tuple(
        name for name in PYTHON_MODULES if importlib.util.find_spec(name) is None
    )
    required = (*CCD_FILES, CLUSTER_FILE, BIOASSEMBLY_DIR, BASELINE_INDEX)
    if data_root is None:
        missing_files = required
    else:
        missing_files = tuple(
            relative for relative in required if not (data_root / relative).exists()
        )
    return PreprocessReadiness(
        data_root=None if data_root is None else str(data_root),
        missing_python_modules=missing_modules,
        missing_files=missing_files,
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
    limit: int | None = None,
) -> list[SampleRecord]:
    """Read a Protenix indices CSV, including the gzipped released file."""
    opener = gzip.open if path.suffix == ".gz" else open
    records: list[SampleRecord] = []
    with opener(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            pdb_id = row["pdb_id"]
            records.append(
                index_row_to_record(
                    row,
                    dataset_version=dataset_version,
                    license_id=license_id,
                    structure_path=str(structure_dir / f"{pdb_id}.cif"),
                    source_type=source_type,
                )
            )
            if limit is not None and len(records) >= limit:
                break
    return records
