"""Use frozen same-mesh training donors, at most one per training batch."""

from collections import defaultdict
from dataclasses import dataclass
from math import sqrt
from statistics import median, pstdev

from .settings import FIELDS


@dataclass
class Reference:
    rows: list
    scales: dict
    medians: dict


@dataclass
class Candidate:
    batch_id: str
    distance: float
    donor: dict


@dataclass
class Estimate:
    value: float | None
    donors: int
    nearest: float | None
    reason: str
    batches: tuple = ()
    total_distance: float | None = None


def fit_reference(rows, k):
    groups = defaultdict(list)
    for row in rows:
        groups[row['shade_class']].append(row)
    if not groups:
        raise ValueError('缺少训练批')
    references = {}
    for key, members in groups.items():
        columns = {field: [row[field] for row in members] for field in FIELDS}
        if len(members) >= k:
            references[key] = Reference(members, {field: pstdev(values) for field, values in columns.items()},
                                        {field: median(values) for field, values in columns.items()})
    if not references:
        raise ValueError('没有遮阳网档位达到所选邻居数')
    return references


def _anchors(row, target, reference, min_anchors):
    return [field for field in FIELDS if field != target and row[field] is not None
            and reference.scales[field] > 0]


def candidates(row, target, references, min_anchors):
    """Nearest donor from every distinct training batch, shortest first.

    One batch may only contribute one donor so a single drifting probe batch
    cannot dominate an imputed cell. Returns ``(candidates, reason)``.
    """
    reference = references.get(row['shade_class'])
    if reference is None:
        return [], '同档训练读数不足'
    anchors = _anchors(row, target, reference, min_anchors)
    if len(anchors) < min_anchors:
        return [], '有效已测字段不足'
    nearest = {}
    for donor in reference.rows:
        squared = [(row[field] - donor[field]) ** 2 / reference.scales[field] ** 2 for field in anchors]
        distance = sqrt(sum(squared) / len(squared))
        current = nearest.get(donor['batch_id'])
        if current is None or (distance, donor['reading_id']) < (current.distance, current.donor['reading_id']):
            nearest[donor['batch_id']] = Candidate(donor['batch_id'], distance, donor)
    return sorted(nearest.values(), key=lambda item: (item.distance, item.batch_id)), ''


def predict(row, target, references, k, min_anchors, chosen=None):
    """Estimate a missing cell from exactly ``k`` distinct-batch neighbors."""
    if chosen is None:
        ordered, reason = candidates(row, target, references, min_anchors)
        if reason:
            return Estimate(None, 0, None, reason)
        if len(ordered) < k:
            return Estimate(None, 0, None, '同档不同训练批供体不足')
        chosen = ordered[:k]
    if len(chosen) < k:
        return Estimate(None, 0, None, '同档不同训练批供体不足')
    shortest = chosen[0].distance
    if shortest == 0:
        zeros = [neighbor for neighbor in chosen if neighbor.distance == 0]
        estimate = sum(neighbor.donor[target] for neighbor in zeros) / len(zeros)
    else:
        # Relative inverse distances avoid overflow for very close donors.
        weights = [shortest / neighbor.distance for neighbor in chosen]
        estimate = sum(weight * neighbor.donor[target] for weight, neighbor in zip(weights, chosen)) / sum(weights)
    return Estimate(estimate, len(chosen), shortest, '',
                    tuple(neighbor.batch_id for neighbor in chosen),
                    sum(neighbor.distance for neighbor in chosen))
