import json
import logging

from sqlalchemy import select, update

from src.config.database import Session
from src.constants.workflow import RunStatus
from src.domain.project import analyze
from src.models.dataset import Dataset
from src.models.run import Run
from src.services import allocation
from src.services.audit import record


def recover_jobs():
    with Session.begin() as session:
        session.execute(update(Run).where(Run.status == RunStatus.RUNNING).values(status=RunStatus.QUEUED))


def claim():
    with Session.begin() as session:
        run = session.scalar(select(Run).where(Run.status == RunStatus.QUEUED)
                             .order_by(Run.id).limit(1).with_for_update(skip_locked=True))
        if run is None:
            return None
        run.status = RunStatus.RUNNING
        dataset = session.get(Dataset, run.dataset_id)
        record(session, 'run.started', run.id)
        return run.id, dataset.rows, run.settings


def execute(job):
    run_id, rows, settings = job
    with Session.begin() as session:
        days = allocation.dataset_days(rows)
        # Serialize scheduling of one operating day so two runs submitted at
        # the same time share the day's supply instead of spending it twice.
        allocation.ensure_locks(session, days)
        allocation.release(session, run_id)
        result = None
        error_message = None
        try:
            allocations = allocation.load(session, days)
            result = analyze(rows, settings, allocations)
            json.dumps(result, ensure_ascii=False, allow_nan=False)
        except ValueError as error:
            result = None
            error_message = str(error)
        except Exception:
            logging.getLogger(__name__).exception('计算运行 %s 失败', run_id)
            result = None
            error_message = '计算遇到内部错误，请检查台账后重试。'
        run = session.get(Run, run_id)
        run.status = RunStatus.FAILED if error_message is not None else RunStatus.COMPLETED
        run.result = result
        run.error = error_message
        if result is not None:
            # Proposals occupy supply from now on; approval freezes them and a
            # rejection releases them.
            allocation.book(session, run_id, result)
        record(session, 'run.' + run.status, run.id)
