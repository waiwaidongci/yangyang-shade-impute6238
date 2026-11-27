"""Schedule missing-cell imputation per operating day under daily supply caps.

A missing cell needs exactly ``neighbors`` donors drawn from distinct training
batches, so one drifting probe batch cannot dominate a cell. Every training
batch may supply at most ``batch_supply`` cells on one operating day. The day
is the leading segment of a pending batch id, so the two shifts ``PE-01`` and
``PE-02`` share a day. All pending readings of one day are scheduled in a
single joint solve:

1. maximize the number of readings whose missing cells are all filled;
2. among those, minimize the summed donor distance.

A reading that cannot be filled in full is moved to manual re-measurement as a
whole and consumes no donor slot.

Cells already booked on the same day arrive as ``allocations`` (proposals that
wait for review, plus approved ones). They keep occupying the day's supply so
simultaneously submitted runs share one budget. Approved (``signed``) cells are
also frozen into this run's output unchanged.
"""

from collections import defaultdict
from dataclasses import dataclass, field

from .days import row_day
from .neighbors import candidates, predict
from .settings import FIELDS


@dataclass
class RowWork:
    row: dict
    day: str
    missing: list
    fixed: dict
    open: list
    donors: dict = field(default_factory=dict)
    blocked: str = ''


def _manual_cell(row, name, reason):
    return {'reading_id': row['reading_id'], 'batch_id': row['batch_id'], 'field': name,
            'shade_class': row['shade_class'], 'proposed_value': None, 'donors': 0,
            'donor_batches': '', 'nearest_distance': None, 'total_distance': None,
            'reason': reason, 'frozen': False, 'locked': False}


def _valued_cell(row, name, estimate):
    return {'reading_id': row['reading_id'], 'batch_id': row['batch_id'], 'field': name,
            'shade_class': row['shade_class'], 'proposed_value': estimate.value,
            'donors': estimate.donors, 'donor_batches': ';'.join(estimate.batches),
            'nearest_distance': estimate.nearest, 'total_distance': estimate.total_distance,
            'reason': '', 'frozen': False, 'locked': False}


def _fixed_cell(allocation):
    signed = allocation.get('status') == 'signed'
    return {'reading_id': allocation['reading_id'], 'batch_id': allocation['batch_id'],
            'field': allocation['field'], 'shade_class': allocation['shade_class'],
            'proposed_value': allocation['value'], 'donors': allocation['donor_count'],
            'donor_batches': ';'.join(allocation['donor_batches']),
            'nearest_distance': allocation.get('nearest_distance'),
            'total_distance': allocation.get('total_distance'),
            'reason': '' if signed else '沿用同日待签补记', 'frozen': signed, 'locked': True}


def _prepare(day, rows, references, options, fixed_index):
    works = []
    for row in sorted(rows, key=lambda item: item['reading_id']):
        missing = [name for name in FIELDS if row[name] is None]
        if not missing:
            continue
        fixed, open_fields = {}, []
        for name in missing:
            key = (day, row['reading_id'], name)
            if key in fixed_index:
                fixed[name] = fixed_index[key]
            else:
                open_fields.append(name)
        donors, blocked = {}, ''
        for name in open_fields:
            ordered, reason = candidates(row, name, references, options['min_anchors'])
            if reason:
                blocked = reason
                break
            if len(ordered) < options['neighbors']:
                blocked = '同档不同训练批供体不足'
                break
            donors[name] = ordered
        works.append(RowWork(row, day, missing, fixed, open_fields, donors, blocked))
    return works


def _greedy(works, options, supply, used):
    """Cheapest-merit packing used when scipy is unavailable."""
    k = options['neighbors']
    budget = defaultdict(lambda: supply,
                         {batch: max(0, supply - count) for batch, count in used.items()})
    ranked = []
    for index, work in enumerate(works):
        if not work.open or work.blocked:
            continue
        picked = {name: work.donors[name][:k] for name in work.open}
        merit = sum(candidate.distance for selected in picked.values() for candidate in selected)
        ranked.append((merit, index, picked))
    ranked.sort(key=lambda item: (item[0], item[1]))
    chosen = {}
    for _, index, picked in ranked:
        needs = defaultdict(int)
        for selected in picked.values():
            for candidate in selected:
                needs[candidate.batch_id] += 1
        if all(budget[batch] >= count for batch, count in needs.items()):
            for batch, count in needs.items():
                budget[batch] -= count
            chosen[index] = picked
    return chosen


def _solve(works, options, supply, used):
    solver = [(index, work) for index, work in enumerate(works) if work.open and not work.blocked]
    if not solver:
        return {}
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError:  # pragma: no cover - exercised only without scipy
        return _greedy(works, options, supply, used)

    k = options['neighbors']
    z_index, x_index = {}, {}
    cursor = 0
    for index, _ in solver:
        z_index[index] = cursor
        cursor += 1
    for index, work in solver:
        for name in work.open:
            for candidate in work.donors[name]:
                x_index[(index, name, candidate.batch_id)] = cursor
                cursor += 1

    terms, lower, upper = [], [], []

    def add(row_terms, low, high):
        terms.append(row_terms)
        lower.append(low)
        upper.append(high)

    # k selected donor batches per cell, and a reading is filled only when
    # every one of its open cells is filled.
    for index, work in solver:
        for name in work.open:
            linkage = {z_index[index]: -k}
            for candidate in work.donors[name]:
                linkage[x_index[(index, name, candidate.batch_id)]] = 1
            add(linkage, 0, 0)

    per_batch = defaultdict(dict)
    for index, work in solver:
        for name in work.open:
            for candidate in work.donors[name]:
                per_batch[candidate.batch_id][x_index[(index, name, candidate.batch_id)]] = 1
    for batch, batch_terms in per_batch.items():
        add(batch_terms, -float('inf'), max(0, supply - used.get(batch, 0)))

    def matrix():
        rows, cols, data = [], [], []
        for r, row_terms in enumerate(terms):
            for c, value in row_terms.items():
                rows.append(r)
                cols.append(c)
                data.append(value)
        return coo_matrix((data, (rows, cols)), shape=(len(terms), cursor))

    integrality = [1] * cursor
    bounds = Bounds([0] * cursor, [1] * cursor)

    count_cost = [0.0] * cursor
    for position in z_index.values():
        count_cost[position] = -1.0
    phase = milp(count_cost, integrality=integrality, bounds=bounds,
                 constraints=[LinearConstraint(matrix(), lower, upper)])
    if not phase.success:
        return _greedy(works, options, supply, used)
    target = int(round(-phase.fun))

    terms.append({position: 1 for position in z_index.values()})
    lower.append(target)
    upper.append(target)
    distance_cost = [0.0] * cursor
    for (index, name, batch), position in x_index.items():
        distance_cost[position] = next(
            candidate.distance for candidate in works[index].donors[name]
            if candidate.batch_id == batch)
    refined = milp(distance_cost, integrality=integrality, bounds=bounds,
                   constraints=[LinearConstraint(matrix(), lower, upper)])
    solution = refined.x if refined.success else phase.x

    chosen = {}
    for index, work in solver:
        picked = {}
        for name in work.open:
            selected = [candidate for candidate in work.donors[name]
                        if solution[x_index[(index, name, candidate.batch_id)]] > 0.5]
            if len(selected) == k:
                picked[name] = sorted(selected, key=lambda item: (item.distance, item.batch_id))
        if len(picked) == len(work.open):
            chosen[index] = picked
    return chosen


def schedule(rows, references, options, allocations=None):
    """Return ``(cells, remeasure)`` for every pending reading in ``rows``.

    ``allocations`` holds cells already booked on the same days (other runs'
    proposals and approved cells). Each one is a real missing cell that is
    already covered, so this run neither re-proposes it nor spends its donor
    slots again; simultaneously submitted runs therefore share one budget.
    Approved (``signed``) cells are frozen into the output; proposals still
    awaiting review are carried over unlocked.
    """
    allocations = allocations or []
    fixed_index = {(item['day'], item['reading_id'], item['field']): item for item in allocations}
    used = defaultdict(lambda: defaultdict(int))
    for item in allocations:
        for batch in item['donor_batches']:
            used[item['day']][batch] += 1

    grouped = defaultdict(list)
    for row in rows:
        grouped[row_day(row)].append(row)

    cells, remeasure = [], []
    for day in sorted(grouped):
        works = _prepare(day, grouped[day], references, options, fixed_index)
        chosen = _solve(works, options, options['batch_supply'], used[day])
        for index, work in enumerate(works):
            row = work.row
            for allocation in work.fixed.values():
                cells.append(_fixed_cell(allocation))
            if not work.open:
                continue
            if not work.blocked and index in chosen:
                for name in work.open:
                    estimate = predict(row, name, references, options['neighbors'],
                                       options['min_anchors'], chosen=chosen[index][name])
                    cells.append(_valued_cell(row, name, estimate))
                continue
            reason = work.blocked or '训练批每日供数额度不足，整条转补测'
            for name in work.open:
                cells.append(_manual_cell(row, name, reason))
            remeasure.append({'reading_id': row['reading_id'], 'batch_id': row['batch_id'],
                              'shade_class': row['shade_class'],
                              'missing_fields': ';'.join(work.missing), 'reason': reason})

    order = {name: position for position, name in enumerate(FIELDS)}
    cells.sort(key=lambda item: (item['reading_id'], order[item['field']]))
    remeasure.sort(key=lambda item: item['reading_id'])
    return cells, remeasure
