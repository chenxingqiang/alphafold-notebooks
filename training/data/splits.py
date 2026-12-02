"""Temporal and homology splits that keep complexes intact."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from training.data.manifest import ManifestError, SampleRecord, require_unique_sample_ids


class LeakageError(ValueError):
    """One sequence cluster landed in more than one evaluation split."""


@dataclass(frozen=True)
class SplitPolicy:
    """Inclusive cutoffs. ``train_cutoff`` must be earlier than ``valid_cutoff``."""

    train_cutoff: str
    valid_cutoff: str


@dataclass(frozen=True)
class SplitAssignment:
    sample_id: str
    split: str
    reason: str


def assign_splits(
    records: list[SampleRecord],
    policy: SplitPolicy,
) -> list[SplitAssignment]:
    """Assign train/valid/test, then drop complexes that would cross a split.

    A sequence cluster is dated by its earliest release. If that date is on or
    before the training cutoff, every member stays in train, including later
    homologs. A structure group whose members would otherwise fall into
    different splits is marked ``excluded_conflict``.
    """
    require_unique_sample_ids(records)
    train_cutoff = date.fromisoformat(policy.train_cutoff)
    valid_cutoff = date.fromisoformat(policy.valid_cutoff)
    if train_cutoff >= valid_cutoff:
        raise ValueError("train_cutoff must be earlier than valid_cutoff")

    by_cluster: dict[str, list[SampleRecord]] = defaultdict(list)
    for record in records:
        by_cluster[record.sequence_cluster_id].append(record)

    cluster_split: dict[str, str] = {}
    for cluster_id, members in by_cluster.items():
        earliest = min(date.fromisoformat(member.release_date) for member in members)
        if earliest <= train_cutoff:
            cluster_split[cluster_id] = "train"
        elif earliest <= valid_cutoff:
            cluster_split[cluster_id] = "valid"
        else:
            cluster_split[cluster_id] = "test"

    preliminary = [
        SplitAssignment(
            sample_id=record.sample_id,
            split=cluster_split[record.sequence_cluster_id],
            reason=f"cluster_{cluster_split[record.sequence_cluster_id]}",
        )
        for record in records
    ]
    by_id = {record.sample_id: record for record in records}
    grouped: dict[str, list[SplitAssignment]] = defaultdict(list)
    for assignment in preliminary:
        group_id = by_id[assignment.sample_id].structure_group_id
        grouped[group_id].append(assignment)

    resolved: dict[str, SplitAssignment] = {}
    for group_id, members in grouped.items():
        splits = {member.split for member in members}
        if len(splits) == 1:
            for member in members:
                resolved[member.sample_id] = member
            continue
        spanned = ",".join(sorted(splits))
        reason = f"excluded_conflict: structure group {group_id} would span {spanned}"
        for member in members:
            resolved[member.sample_id] = SplitAssignment(
                sample_id=member.sample_id,
                split="excluded_conflict",
                reason=reason,
            )

    return [resolved[record.sample_id] for record in records]


def assert_no_homology_leakage(
    records: list[SampleRecord],
    assignments: list[SplitAssignment],
) -> None:
    """Fail when one sequence cluster occupies two real splits.

    ``excluded_conflict`` is not a training or evaluation split, so a complex
    removed from the pools does not count as leakage.
    """
    require_unique_sample_ids(records)
    seen_assignments: set[str] = set()
    for assignment in assignments:
        if assignment.sample_id in seen_assignments:
            raise ManifestError(f"duplicate sample_id {assignment.sample_id}")
        seen_assignments.add(assignment.sample_id)
    split_by_id = {assignment.sample_id: assignment.split for assignment in assignments}
    seen: dict[str, set[str]] = defaultdict(set)
    for record in records:
        seen[record.sequence_cluster_id].add(split_by_id[record.sample_id])
    for cluster_id, splits in seen.items():
        real_splits = splits - {"excluded_conflict"}
        if len(real_splits) > 1:
            joined = ",".join(sorted(real_splits))
            raise LeakageError(
                f"sequence cluster {cluster_id} appears in multiple splits: {joined}"
            )
