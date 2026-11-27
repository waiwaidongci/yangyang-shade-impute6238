from sqlalchemy import JSON, ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class CellAllocation(Base):
    """One imputed cell that holds a slot in its training batch's daily supply.

    A cell is ``pending`` while its run waits for review: it already occupies
    the day's supply. Approval flips it to ``signed`` and it stays frozen and
    keeps occupying; rejection releases it.
    """

    __tablename__ = 'cell_allocations'
    __table_args__ = (UniqueConstraint('day', 'reading_id', 'field', name='uq_cell_allocation'),)

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey('analysis_runs.id'), index=True)
    day: Mapped[str] = mapped_column(String(40), index=True)
    reading_id: Mapped[str] = mapped_column(String(40))
    batch_id: Mapped[str] = mapped_column(String(40))
    field: Mapped[str] = mapped_column(String(16))
    shade_class: Mapped[str] = mapped_column(String(40))
    value: Mapped[float] = mapped_column()
    donor_count: Mapped[int] = mapped_column()
    donor_batches: Mapped[list] = mapped_column(JSON)
    nearest_distance: Mapped[float | None] = mapped_column(nullable=True)
    total_distance: Mapped[float | None] = mapped_column(nullable=True)
    status: Mapped[str] = mapped_column(String(16), index=True)
    created_at: Mapped[str] = mapped_column(String(32))


class DayLock(Base):
    """Row used to serialize scheduling for one operating day."""

    __tablename__ = 'day_locks'

    day: Mapped[str] = mapped_column(String(40), primary_key=True)
