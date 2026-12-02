"""Feature keys a Protenix training batch must carry.

The names match ``get_data_shape_dict`` in the pinned checkout
``protenix/data/utils.py``. Shapes are checked by the upstream pipeline.
This module only rejects a batch that is missing a key, so a launch fails
before the model is constructed.
"""

from __future__ import annotations

from typing import Mapping

# Token, reference, MSA, template, and bond features, plus the extra crop keys.
FEATURE_KEYS = (
    "residue_index",
    "token_index",
    "asym_id",
    "entity_id",
    "sym_id",
    "restype",
    "entity_mol_id",
    "mol_id",
    "mol_atom_index",
    "ref_pos",
    "ref_mask",
    "ref_element",
    "ref_charge",
    "ref_atom_name_chars",
    "ref_space_uid",
    "msa",
    "has_deletion",
    "deletion_value",
    "profile",
    "deletion_mean",
    "template_restype",
    "template_all_atom_mask",
    "template_all_atom_positions",
    "template_pseudo_beta_mask",
    "template_backbone_frame_mask",
    "template_distogram",
    "template_unit_vector",
    "token_bonds",
    "is_protein",
    "is_rna",
    "is_dna",
    "is_ligand",
    "distogram_rep_atom_mask",
    "pae_rep_atom_mask",
    "plddt_m_rep_atom_mask",
    "modified_res_mask",
    "bond_mask",
    "resolution",
    "atom_to_token_idx",
    "atom_to_tokatom_idx",
    "is_distillation",
)

LABEL_KEYS = (
    "coordinate",
    "coordinate_mask",
    "has_frame",
    "frame_atom_index",
    "interested_ligand_mask",
    "pocket_mask",
)

BATCH_DICT_KEYS = ("input_feature_dict", "label_full_dict", "label_dict")


class FeatureContractError(ValueError):
    """A training batch is missing a mapping or a required key."""


def validate_structure_batch(batch: Mapping) -> None:
    """Require the three Protenix dictionaries and their training keys."""
    for name in BATCH_DICT_KEYS:
        value = batch.get(name)
        if not isinstance(value, Mapping):
            raise FeatureContractError(f"{name} must be a mapping")
    _require_keys(batch["input_feature_dict"], FEATURE_KEYS, "input_feature_dict")
    _require_keys(batch["label_full_dict"], LABEL_KEYS, "label_full_dict")
    _require_keys(batch["label_dict"], LABEL_KEYS, "label_dict")


def _require_keys(mapping: Mapping, required: tuple[str, ...], name: str) -> None:
    missing = [key for key in required if key not in mapping]
    if missing:
        raise FeatureContractError(f"{name} missing {missing}")
