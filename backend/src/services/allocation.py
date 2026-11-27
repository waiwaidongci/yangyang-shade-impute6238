"""Book, freeze, and release per-day supply for imputed cells.

A run never spends more than ``batch_supply`` cells from one training batch on
one operating day. Booked cells stay reserved while their run waits for review,
so two shifts scheduled at the same time share the same budget. Approving a run
freezes its cells and keeps them occupying; rejecting it releases them.
"""

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError

from src.domain.days import split_batch
from src.models.allocation import CellAllocation, DayLock
from src.utils.time import utc_stamp

ACTIVE = ('proposed', 'signed')


def dataset_days(rows):
    return sorted({split_batch(row['batch_id'])[0] for row in rows if row['partition'] == 'pending'})


def ensure_locks(session, days):
    """Create and lock one row per operating day so scheduling runs serialize."""
    for day in days:
        try:
            with session.begin_nested():
                session.add(DayLock(day=day))
        except IntegrityError:
            pass
    session.execute(select(DayLock).where(DayLock.day.in_(days))
                    .order_by(DayLock.day).with_for_update())


def load(session, days):
    if not days:
        return []
    cells = session.scalars(select(CellAllocation)
                            .where(CellAllocation.day.in_(days), CellAllocation.status.in_(ACTIVE))
                            .order_by(CellAllocation.id))
    return [{'day': cell.day, 'reading_id': cell.reading_id, 'field': cell.field,
             'batch_id': cell.batch_id, 'shade_class': cell.shade_class, 'value': cell.value,
             'donor_count': cell.donor_count, 'donor_batches': tuple(cell.donor_batches),
             'nearest_distance': cell.nearest_distance, 'total_distance': cell.total_distance,
             'status': cell.status, 'run_id': cell.run_id} for cell in cells]


def release(session, run_id):
    """Drop a run's own unaudited proposals; signed cells are never released."""
    session.execute(delete(CellAllocation)
                    .where(CellAllocation.run_id == run_id, CellAllocation.status == 'proposed'))


def book(session, run_id, result):
    """Store this run's fresh proposals as occupying cells."""
    release(session, run_id)
    created = 0
    for table in (result or {}).get('tables', []):
        if table.get('key') != 'missing_cells':
            continue
        for row in table['rows']:
            if row['proposed_value'] is None or row.get('locked'):
                continue
            batches = tuple(batch for batch in str(row.get('donor_batches', '')).split(';') if batch)
            session.add(CellAllocation(
                run_id=run_id, day=split_batch(row['batch_id'])[0], reading_id=row['reading_id'],
                batch_id=row['batch_id'], field=row['field'], shade_class=row['shade_class'],
                value=row['proposed_value'], donor_count=row['donors'],
                donor_batches=list(batches), nearest_distance=row.get('nearest_distance'),
                total_distance=row.get('total_distance'), status='proposed',
                created_at=utc_stamp()))
            created += 1
    session.flush()
    return created


def sign(session, run_id, result):
    """Freeze every cell this run hands over, whichever run first proposed it.

    A run may adopt cells another pending run already booked on the same day.
    Approving this run signs them too, so a later rejection of the other run
    cannot drop a cell that this approved handover relies on. If an adopted
    cell's original booking was already released, one signed row is restored
    from this run's own output. Re-signing only flips status, so retries never
    charge supply twice.
    """
    days = set()
    covered = {}
    for table in (result or {}).get('tables', []):
        if table.get('key') != 'missing_cells':
            continue
        for row in table['rows']:
            day = split_batch(row['batch_id'])[0]
            key = (day, row['reading_id'], row['field'])
            days.add(day)
            if row['proposed_value'] is not None:
                covered[key] = row
    if not covered:
        session.flush()
        return
    existing = {(cell.day, cell.reading_id, cell.field): cell for cell in session.scalars(
        select(CellAllocation).where(CellAllocation.day.in_(days)))}
    for key, row in covered.items():
        cell = existing.get(key)
        if cell is not None:
            cell.status = 'signed'
            continue
        batches = tuple(batch for batch in str(row.get('donor_batches', '')).split(';') if batch)
        session.add(CellAllocation(
            run_id=run_id, day=key[0], reading_id=row['reading_id'], batch_id=row['batch_id'],
            field=row['field'], shade_class=row['shade_class'], value=row['proposed_value'],
            donor_count=row['donors'], donor_batches=list(batches),
            nearest_distance=row.get('nearest_distance'), total_distance=row.get('total_distance'),
            status='signed', created_at=utc_stamp()))
    session.flush()
