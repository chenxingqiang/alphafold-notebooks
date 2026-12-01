"""Shared builders for structure-training contract tests."""

from training.configs.schema import TrainingConfig, validate_training_config
from training.data.manifest import SampleRecord


def make_record(**overrides) -> SampleRecord:
    data = dict(
        sample_id="pdb_7xyz_A",
        source_type="experimental",
        database="PDB",
        release_date="2020-01-15",
        structure_format="mmcif",
        structure_path="structures/7xyz.cif",
        assembly_id="1",
        sequence_hash="sha256:abc",
        sequence_cluster_id="cluster_001",
        structure_cluster_id="struct_001",
        structure_group_id="7xyz",
        msa_path="msa/7xyz.a3m",
        template_path="templates/7xyz",
        msa_version="msa_v1",
        template_version="template_v1",
        resolution=2.1,
        teacher_confidence=None,
        quality_weight=1.0,
        teacher_model=None,
        teacher_version=None,
        license_id="PDB-CC0",
        split=None,
        dataset_version="D1",
    )
    data.update(overrides)
    return SampleRecord(**data)


def make_config(*, validate: bool = True, **overrides) -> TrainingConfig:
    data = dict(
        mode="finetune",
        backend="protenix",
        model_name="protenix_base_default_v1.0.0",
        train_manifest="data/manifests/train.jsonl",
        valid_manifest="data/manifests/valid.jsonl",
        optimizer_name="adamw",
        learning_rate=1e-4,
        weight_decay=0.01,
        distributed_strategy="ddp",
        precision="bf16",
        crop_size=384,
        ema_decay=0.999,
        strategy="full",
        trainable_groups=(),
        alpha_diffusion=1.0,
        alpha_distogram=1.0,
        resume_training=None,
        initialize_from_pretrained="pretrained.pt",
        seed=0,
        dataset_version="D1",
        output_dir="output/finetune",
        save_interval=1000,
        num_gpus=8,
        gpu_model="8xA800-80GB",
    )
    data.update(overrides)
    config = TrainingConfig(**data)
    if validate:
        return validate_training_config(config)
    return config
