"""离线分类评价：拒识计入漏检，未审核样本不进入准确率分母。"""
from __future__ import annotations

from collections import Counter
import math


REVIEWED = frozenset({'reviewed', 'user_confirmed'})


def reviewed_class(sample, *, allow_synthetic=False):
    label = sample.get('label') or {}
    permitted = REVIEWED | ({'synthetic'} if allow_synthetic else set())
    visible = label.get('visibility') == 'visible'
    reviewed_absence = (label.get('visibility') == 'absent' and sample.get('annotation_complete') is True)
    if (label.get('status') not in permitted or not (visible or reviewed_absence)
            or sample.get('synthetic', False) and not allow_synthetic):
        return None
    return label.get('class_id')


def dataset_readiness(document):
    counts, groups = Counter(), {}
    split_groups = {}
    pending = 0
    for sample in document.get('samples', []):
        label = reviewed_class(sample)
        if label is None:
            pending += 1
            continue
        counts[label] += 1
        groups.setdefault(label, set()).add(sample['group_id'])
        split_groups.setdefault(label, {}).setdefault(sample['split'], set()).add(sample['group_id'])
    declared = {row['id'] if isinstance(row, dict) else row for row in document.get('classes', [])}
    reasons = []
    for label in sorted(declared):
        if not counts[label]:
            reasons.append(f'{label}:没有已审核可见样本')
        elif len(groups[label]) < 3:
            reasons.append(f'{label}:独立来源组少于3，不能分出独立训练/验证/测试')
        for split in ('train', 'validation', 'test'):
            if not split_groups.get(label, {}).get(split):
                reasons.append(f'{label}:缺少{split}已审核来源组')
    if len([label for label in declared if counts[label]]) < 2:
        reasons.append('至少需要两个有审核样本的类别，不能仅用一个蛋序列训练判别器')
    return dict(reviewed_visible_samples=dict(counts), pending_or_insufficient=pending,
                independent_groups={key: len(value) for key, value in groups.items()},
                ready_for_independent_evaluation=not reasons, gaps=reasons,
                production_approved=False)


def classification_metrics(rows, classes):
    """rows: true_label/predicted_label，None预测为拒识，不从score猜真值。"""
    classes = tuple(classes)
    rows = [row for row in rows if row.get('true_label') in classes]
    confusion = {label: Counter() for label in classes}
    for row in rows:
        prediction = row.get('predicted_label')
        confusion[row['true_label']][prediction if prediction in classes else 'abstain'] += 1
    result = {}
    for label in classes:
        tp = sum(row.get('predicted_label') == label and row['true_label'] == label for row in rows)
        fp = sum(row.get('predicted_label') == label and row['true_label'] != label for row in rows)
        fn = sum(row.get('predicted_label') != label and row['true_label'] == label for row in rows)
        result[label] = dict(tp=tp, fp=fp, fn=fn, support=tp+fn,
                             precision=tp/(tp+fp) if tp+fp else None,
                             recall=tp/(tp+fn) if tp+fn else None)
    return dict(labeled_samples=len(rows),
                accuracy=sum(row.get('predicted_label') == row['true_label'] for row in rows)/len(rows) if rows else None,
                abstentions=sum(row.get('predicted_label') not in classes for row in rows),
                coverage=sum(row.get('predicted_label') in classes for row in rows)/len(rows) if rows else None,
                per_class=result, confusion={key: dict(value) for key, value in confusion.items()},
                scope='已标注候选区域分类；不是完整小地图检测召回率')


def percentile(values, percent):
    values = sorted(float(value) for value in values if value is not None and math.isfinite(value))
    if not values:
        return None
    return values[max(0, math.ceil(len(values)*percent/100)-1)]


def latency_summary(values):
    values = list(values)
    return dict(count=len(values), p50_ms=percentile(values, 50), p95_ms=percentile(values, 95),
                max_ms=max(values) if values else None)
