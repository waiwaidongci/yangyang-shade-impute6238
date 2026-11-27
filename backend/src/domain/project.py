"""Run the nursery sensor imputation workflow on one validated dataset."""

from .evaluation import evaluate
from .fixtures import demo_rows
from .neighbors import fit_reference
from .records import normalize_rows
from .reports import assemble, handover
from .settings import SPEC, parse_options

__all__ = ['SPEC', 'analyze', 'demo_rows', 'normalize_rows']


def analyze(rows, settings, allocations=None):
    """Analyze one dataset.

    ``allocations`` are cells already booked on the same operating days — both
    proposals still awaiting review and approved ones. They keep occupying the
    day's per-batch supply; approved cells are also frozen into the output.
    """
    options = parse_options(settings)
    rows = normalize_rows(rows)
    training = [row for row in rows if row['partition'] == 'train']
    holdout = [row for row in rows if row['partition'] == 'holdout']
    pending = [row for row in rows if row['partition'] == 'pending']
    references = fit_reference(training, options['neighbors'])
    details, scores = evaluate(holdout, references, options)
    cells, remeasure = handover(pending, references, options, allocations or [])
    return assemble(cells, remeasure, details, scores, references)
