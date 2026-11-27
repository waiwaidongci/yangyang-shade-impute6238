"""Map a batch identifier to the operating day it belongs to.

Pending batch ids follow ``<day>-<shift>``, so ``PE-01`` and ``PE-02`` are the
two shifts of operating day ``PE`` and share one day's donor supply.
"""


def split_batch(batch_id):
    if '-' in batch_id:
        day, shift = batch_id.split('-', 1)
        return day, shift
    return batch_id, ''


def row_day(row):
    return split_batch(row['batch_id'])[0]
