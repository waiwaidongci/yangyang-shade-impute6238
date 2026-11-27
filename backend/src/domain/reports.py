"""Generate per-cell handover items, preparation statistics, and tabular evidence."""

from .scheduling import schedule
from .settings import FIELDS

CELL_COLUMNS = ['reading_id', 'batch_id', 'field', 'shade_class', 'proposed_value', 'donors',
                'donor_batches', 'nearest_distance', 'total_distance', 'frozen', 'locked', 'reason']
REMEASURE_COLUMNS = ['reading_id', 'batch_id', 'shade_class', 'missing_fields', 'reason']


def make_table(key, title, columns, rows):
    data = [{name: round(value, 6) if isinstance(value, float) else value
             for name, value in row.items()} for row in rows]
    return {'key': key, 'title': title, 'columns': columns, 'rows': data}


def handover(rows, references, options, allocations=None):
    return schedule(rows, references, options, allocations)


def assemble(cells, remeasure, details, scores, references):
    ready = sum(row['proposed_value'] is not None for row in cells)
    frozen = sum(row['frozen'] for row in cells)
    compared = sum(row['compared'] for row in scores)
    scales = [{'shade_class': shade, 'field': field, 'training_rows': len(ref.rows),
               'training_scale': ref.scales[field], 'training_median': ref.medians[field]}
              for shade, ref in sorted(references.items()) for field in FIELDS]
    return {
        'summary': f'{len(details)} 个留出读数单元完成遮挡，其中 {compared} 个可进行同口径对比。'
                   f'{len(cells)} 个待补单元中，{ready} 个有建议值（{frozen} 个沿用已签冻结值），'
                   f'{len(cells)-ready} 个需人工补测；{len(remeasure)} 条测次整条转补测。',
        'metrics': {'留出遮挡单元': len(details), '有效配对覆盖率': round(compared / len(details), 6),
                    '可建议单元': ready, '冻结单元': frozen, '待人工补测单元': len(cells) - ready,
                    '整条转补测测次': len(remeasure)},
        'warnings': ['遮挡回测评估单字段随机缺测，设备断连造成的多列缺测可能没有足够不同训练批供体。',
                     '同一天两班联合排程：优先让整条补齐的测次最多，其次使供体总距离最短。'],
        'tables': [
            make_table('missing_cells', '缺测建议交班', CELL_COLUMNS, cells),
            make_table('remeasure', '整条转补测清单', REMEASURE_COLUMNS, remeasure),
            make_table('holdout_mae', '分字段遮挡误差', ['field', 'attempted', 'compared', 'knn_mae', 'median_mae'], scores),
            make_table('masked_holdout', '留出遮挡明细', ['reading_id', 'batch_id', 'field', 'actual',
                       'predicted', 'baseline', 'reason'], details),
            make_table('frozen_reference', '训练尺度与基准', ['shade_class', 'field', 'training_rows',
                       'training_scale', 'training_median'], scales),
        ],
    }
