"""只评价显式记录的导航预测与独立真值，不采集、推理或调用运行时。

公开接口：read_navigation_evidence(path)、validate_navigation_evidence(document)、
evaluate_navigation_evidence(document, *, max_position_error_m=None)。文件为 UTF-8
JSON，至多 8 MiB / 10000 行；根对象为 {schema: 1, task: heading|localization,
samples: [...]}。每行必须提供 id、group_id、source_frame_id、captured_at、
prediction、truth。heading 使用度数；position 使用同坐标系的 [x, y]。
prediction 必须有任务值、accepted 布尔值、captured_at，可选 completed_at；
拒识的任务值允许 null。truth 必须有任务值（允许 null）、review_status
(reviewed|pending)、source (manual_visual|independent_bigmap|measured|model_prediction)、
independent 布尔值，可选 frame_id。扩展 JSON 元数据（包括 confidence）不参与判真。

时间使用原记录同一组时钟下的秒数：预测采集时间须等于来源时间，完成时间不得
早于采集；每组按输入顺序检查来源时间非递减，不重排以掩盖回退。样本 ID 全局
唯一，非空来源帧 ID 在组内唯一（不同组可重用帧号）；帧 ID 为字符串或非负整数，
未知来源帧为 null。truth.frame_id 提供时必须与非空来源帧严格一致。

只有 reviewed、independent=true、非 model_prediction 且有值的真值算已标注。
误差只统计其中 accepted=true 的行；拒识保留在覆盖率分母，未标注单列。
coverage=accepted/total，labeled_coverage=labeled_accepted/labeled_count。
分位数采用 nearest-rank；圆周绝对误差范围 [0, 180]，严重误差为 >=45 度。
定位距离先按原单位统计，仅有显式正数 units_per_meter 的行转换为米。
定位必须声明 max_position_error_m（允许 0），误接受为米制误差严格大于该值；
无米制比较时 count/rate 为 null，unknown_count 保留全部不可核验的已接受行。
可选 latency_ms 是原记录延迟，优先于 completed_at-captured_at 的推导值；
报告保留来源，不用当前时间伪造帧龄。输出按 group_id 排序，组内保留原始顺序。
insufficient_labels 仅表示没有独立审核标签，不是样本规模足够的统计结论。
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import stat


MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_SAMPLES = 10000
SEVERE_HEADING_ERROR_DEG = 45.0
TRUTH_SOURCES = frozenset({"manual_visual", "independent_bigmap", "measured", "model_prediction"})


class NavigationEvaluationError(ValueError):
    """输入证据或显式评价参数不满足离线合同。"""


def _number(value, name, *, minimum=None, positive=False):
    if type(value) not in (int, float):
        raise NavigationEvaluationError(f"{name} 必须为有限数值，不能用布尔值或字符串")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or (minimum is not None and value < minimum) or (positive and value <= 0):
        raise NavigationEvaluationError(f"{name} 数值无效")
    return value


def _json_value(value, name="document", depth=0):
    # 连扩展元数据也检查，避免 JSON 中隐藏 NaN、Infinity 或非 JSON 对象。
    if depth > 32:
        raise NavigationEvaluationError("JSON 嵌套超过 32 层")
    if value is None or type(value) in (str, bool):
        return
    if type(value) in (int, float):
        _number(value, name)
    elif type(value) is list:
        for index, child in enumerate(value):
            _json_value(child, f"{name}[{index}]", depth + 1)
    elif type(value) is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise NavigationEvaluationError(f"{name} 的键必须是字符串")
            _json_value(child, f"{name}.{key}", depth + 1)
    else:
        raise NavigationEvaluationError(f"{name} 必须是 JSON 值")


def _object(value, required, name):
    if type(value) is not dict:
        raise NavigationEvaluationError(f"{name} 必须为对象")
    missing = sorted(set(required) - value.keys())
    if missing:
        raise NavigationEvaluationError(f"{name} 缺少字段：{', '.join(missing)}")
    return value


def _identity(value, name, *, frame=False):
    if type(value) is str and value.strip() and value == value.strip():
        return value
    if frame and type(value) is int and value >= 0:
        return value
    raise NavigationEvaluationError(f"{name} 必须为非空标识" + ("或非负整数帧号" if frame else "字符串"))


def _task_value(value, task, name):
    if value is None:
        return
    if task == "heading":
        _number(value, name)
    else:
        if type(value) is not list or len(value) != 2:
            raise NavigationEvaluationError(f"{name} 必须为 [x, y]")
        for index, coordinate in enumerate(value):
            _number(coordinate, f"{name}[{index}]")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise NavigationEvaluationError(f"JSON 对象出现重复键：{key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise NavigationEvaluationError(f"JSON 不允许非有限数值：{value}")


def read_navigation_evidence(path):
    """只读一个显式普通文件；限定实际读取字节数，不递归寻找其他证据。"""
    path = Path(path)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise NavigationEvaluationError("--report 必须是普通 JSON 文件")
    if info.st_size > MAX_FILE_BYTES:
        raise NavigationEvaluationError("JSON 超过 8 MiB 上限")
    with path.open("rb") as source:
        encoded = source.read(MAX_FILE_BYTES + 1)
    if len(encoded) > MAX_FILE_BYTES:
        raise NavigationEvaluationError("JSON 超过 8 MiB 上限")
    try:
        document = json.loads(encoded.decode("utf-8-sig"), object_pairs_hook=_unique_object,
                              parse_constant=_invalid_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise NavigationEvaluationError("无法读取有效 UTF-8 JSON") from error
    return validate_navigation_evidence(document)


def validate_navigation_evidence(document):
    """校验后返回原对象，不填值、不变更接受状态、不修复重复或乱序。"""
    _object(document, ("schema", "task", "samples"), "document")
    if type(document["schema"]) is not int or document["schema"] != 1:
        raise NavigationEvaluationError("schema 必须为整数 1")
    task = document["task"]
    if type(task) is not str or task not in ("heading", "localization"):
        raise NavigationEvaluationError("task 必须为 heading 或 localization")
    samples = document["samples"]
    if type(samples) is not list or len(samples) > MAX_SAMPLES:
        raise NavigationEvaluationError("samples 必须为至多 10000 行的数组")
    _json_value(document)
    value_key = "heading" if task == "heading" else "position"
    seen_ids, seen_frames, last_captured = set(), set(), {}
    for index, sample in enumerate(samples):
        name = f"samples[{index}]"
        _object(sample, ("id", "group_id", "prediction", "truth", "source_frame_id", "captured_at"), name)
        identity = _identity(sample["id"], f"{name}.id")
        group = _identity(sample["group_id"], f"{name}.group_id")
        if identity in seen_ids:
            raise NavigationEvaluationError(f"{name} 重复 id：{identity}")
        seen_ids.add(identity)
        frame = sample["source_frame_id"]
        if frame is not None:
            _identity(frame, f"{name}.source_frame_id", frame=True)
            frame_key = (group, type(frame), frame)
            if frame_key in seen_frames:
                raise NavigationEvaluationError(f"{name} 组内重复 source_frame_id")
            seen_frames.add(frame_key)
        captured = _number(sample["captured_at"], f"{name}.captured_at")
        if group in last_captured and captured < last_captured[group]:
            raise NavigationEvaluationError(f"{name} 组内 captured_at 回退")
        last_captured[group] = captured
        prediction = _object(sample["prediction"], (value_key, "accepted", "captured_at"), f"{name}.prediction")
        if type(prediction["accepted"]) is not bool:
            raise NavigationEvaluationError(f"{name}.prediction.accepted 必须为布尔值")
        _task_value(prediction[value_key], task, f"{name}.prediction.{value_key}")
        if prediction["accepted"] and prediction[value_key] is None:
            raise NavigationEvaluationError(f"{name} 已接受预测必须有 {value_key}")
        prediction_captured = _number(prediction["captured_at"], f"{name}.prediction.captured_at")
        if prediction_captured != captured:
            raise NavigationEvaluationError(f"{name} 预测与来源 captured_at 不一致")
        if "completed_at" in prediction:
            completed = _number(prediction["completed_at"], f"{name}.prediction.completed_at")
            if completed < captured:
                raise NavigationEvaluationError(f"{name} completed_at 早于 captured_at")
            _number((completed - captured) * 1000, f"{name} 推导延迟", minimum=0)
        truth = _object(sample["truth"], (value_key, "review_status", "source", "independent"), f"{name}.truth")
        if truth["review_status"] not in ("reviewed", "pending"):
            raise NavigationEvaluationError(f"{name}.truth.review_status 无效")
        if type(truth["source"]) is not str or truth["source"] not in TRUTH_SOURCES:
            raise NavigationEvaluationError(f"{name}.truth.source 无效")
        if type(truth["independent"]) is not bool:
            raise NavigationEvaluationError(f"{name}.truth.independent 必须为布尔值")
        _task_value(truth[value_key], task, f"{name}.truth.{value_key}")
        truth_frame = truth.get("frame_id")
        if truth_frame is not None:
            _identity(truth_frame, f"{name}.truth.frame_id", frame=True)
            if type(truth_frame) is not type(frame) or truth_frame != frame:
                raise NavigationEvaluationError(f"{name} truth.frame_id 与来源帧不一致")
        if "units_per_meter" in sample:
            _number(sample["units_per_meter"], f"{name}.units_per_meter", positive=True)
        if "latency_ms" in sample:
            _number(sample["latency_ms"], f"{name}.latency_ms", minimum=0)
    return document


def _summary(values):
    values = sorted(values)
    count = len(values)
    return {"count": count, "p50": values[math.ceil(count * .50) - 1] if count else None,
            "p95": values[math.ceil(count * .95) - 1] if count else None,
            "max": values[-1] if count else None}


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _row(sample, task):
    prediction, truth = sample["prediction"], sample["truth"]
    value_key = "heading" if task == "heading" else "position"
    reasons = []
    if truth["review_status"] != "reviewed":
        reasons.append("pending_review")
    if truth["source"] == "model_prediction":
        reasons.append("model_prediction_truth")
    if not truth["independent"]:
        reasons.append("non_independent_truth")
    if truth[value_key] is None:
        reasons.append("missing_truth_value")
    error, meters = None, None
    if prediction["accepted"] and not reasons:
        if task == "heading":
            # 先分别取模，避免两个很大的有限角度相减发生溢出。
            delta = (prediction[value_key] % 360 - truth[value_key] % 360) % 360
            error = min(delta, 360 - delta)
        else:
            # 有限输入相减也可能越界；统一转换为证据校验错误。
            try:
                error = math.hypot(*(p - t for p, t in zip(prediction[value_key], truth[value_key])))
            except OverflowError as cause:
                raise NavigationEvaluationError(f"{sample['id']} 定位距离超出有限数值范围") from cause
            _number(error, f"{sample['id']} 定位距离", minimum=0)
            if "units_per_meter" in sample:
                meters = error / sample["units_per_meter"]
                _number(meters, f"{sample['id']} 米制定位距离", minimum=0)
    latency = sample.get("latency_ms")
    latency_source = "declared" if latency is not None else None
    if latency is None and "completed_at" in prediction:
        latency = (prediction["completed_at"] - sample["captured_at"]) * 1000
        latency_source = "completed_minus_captured"
    return {"id": sample["id"], "group_id": sample["group_id"],
            "source_frame_id": sample["source_frame_id"], "truth_frame_id": truth.get("frame_id"),
            "captured_at": sample["captured_at"], "prediction_captured_at": prediction["captured_at"],
            "completed_at": prediction.get("completed_at"), "accepted": prediction["accepted"],
            "labeled": not reasons, "unlabeled_reasons": reasons,
            "absolute_heading_error_deg": error if task == "heading" else None,
            "position_error_units": error if task == "localization" else None,
            "position_error_m": meters, "units_per_meter": sample.get("units_per_meter"),
            "latency_ms": latency, "latency_source": latency_source}


def _statistics(rows, task, threshold):
    count = len(rows)
    accepted = sum(row["accepted"] for row in rows)
    labeled = sum(row["labeled"] for row in rows)
    labeled_accepted = sum(row["labeled"] and row["accepted"] for row in rows)
    result = {"sample_count": count, "labeled_count": labeled, "unlabeled_count": count - labeled,
              "accepted": accepted, "rejected": count - accepted,
              "labeled_accepted": labeled_accepted, "labeled_rejected": labeled - labeled_accepted,
              "unlabeled_accepted": accepted - labeled_accepted,
              "coverage": _ratio(accepted, count), "labeled_coverage": _ratio(labeled_accepted, labeled),
              "insufficient_labels": labeled == 0, "accuracy_available": labeled_accepted > 0,
              "unlabeled_reasons": dict(sorted(Counter(reason for row in rows
                  for reason in row["unlabeled_reasons"]).items())),
              "latency_ms": _summary([row["latency_ms"] for row in rows if row["latency_ms"] is not None]),
              "latency_sources": dict(sorted(Counter(row["latency_source"] for row in rows
                  if row["latency_source"] is not None).items()))}
    if task == "heading":
        errors = [row["absolute_heading_error_deg"] for row in rows if row["absolute_heading_error_deg"] is not None]
        severe = sum(error >= SEVERE_HEADING_ERROR_DEG for error in errors)
        result["heading"] = {"absolute_error_deg": _summary(errors), "severe_error_count": severe,
                             "severe_error_rate": _ratio(severe, len(errors)),
                             "severe_threshold_deg": SEVERE_HEADING_ERROR_DEG, "severe_comparison": ">="}
    else:
        units = [row["position_error_units"] for row in rows if row["position_error_units"] is not None]
        meters = [row["position_error_m"] for row in rows if row["position_error_m"] is not None]
        false_accepted = sum(error > threshold for error in meters)
        result["localization"] = {"distance_units": _summary(units), "distance_m": _summary(meters),
                                  "missing_scale_count": len(units) - len(meters),
                                  "false_accepted": {"threshold_m": threshold, "comparison": ">",
                                      "count": false_accepted if meters else None,
                                      "evaluated_count": len(meters), "unknown_count": accepted - len(meters),
                                      "rate": _ratio(false_accepted, len(meters))}}
    return result


def evaluate_navigation_evidence(document, *, max_position_error_m=None):
    """返回可 JSON 序列化的总体、分组和逐行统计；不读时钟或外部世界。"""
    validate_navigation_evidence(document)
    task = document["task"]
    if task == "localization":
        if max_position_error_m is None:
            raise NavigationEvaluationError("localization 必须显式提供 max_position_error_m")
        _number(max_position_error_m, "max_position_error_m", minimum=0)
    elif max_position_error_m is not None:
        raise NavigationEvaluationError("heading 不使用 max_position_error_m")
    grouped = {}
    for sample in document["samples"]:
        grouped.setdefault(sample["group_id"], []).append(_row(sample, task))
    groups = {group: _statistics(grouped[group], task, max_position_error_m) for group in sorted(grouped)}
    rows = [row for group in sorted(grouped) for row in grouped[group]]
    overall = _statistics(rows, task, max_position_error_m)
    return {"schema": 1, "task": task,
            "status": "insufficient_labels" if overall["insufficient_labels"] else "complete",
            "scope": "recorded_predictions_only", "production_enabled": False,
            "generalization_claim": False, "no_game_io": True,
            "percentile_method": "nearest_rank", "sample_order": "group_id_sorted_then_original_within_group",
            "error_population": "accepted_with_reviewed_independent_non_model_truth",
            "insufficient_labels": overall["insufficient_labels"],
            "overall": overall, "groups": groups, "rows": rows}
