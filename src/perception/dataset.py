"""独立、只读源数据的离线数据集工具；坐标为存储源图上的整数 xywh。

schema=1 的 source.path/crop.path 均相对 manifest.json 所在目录，roots 必须为
{"source": "."}。只接受有界 PNG/JPEG 和 JSON/JSONL；不导入采集、输入或应用模块。
所有写操作创建新的独占目录，manifest 最后写入；失败时保留本次部分输出供检查。
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import struct
from uuid import uuid4
import zlib

MAX_SAMPLES = 5000
MAX_MANIFEST_BYTES = 8 * 1024 * 1024
MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 1920 * 1080
MAX_OUTPUT_BYTES = 1024 * 1024 * 1024
SPLITS = ("train", "validation", "test", "unassigned")
STATUSES = ("pending", "user_confirmed", "reviewed", "synthetic")
VISIBILITIES = ("visible", "partial", "absent", "unknown")
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_PHASH = re.compile(r"[0-9a-f]{16}\Z")
_PROTECTED = {"configs", "checkpoints", "logs", "cache", "specialkibooutputs", "specialoutputs"}


class DatasetError(ValueError):
    """来源、标注或数据边界不成立；不猜测缺失值。"""


def _require(condition, message):
    if not condition:
        raise DatasetError(message)


def _text(value, field, *, nullable=False):
    _require(nullable and value is None or isinstance(value, str) and 0 < len(value) <= 1024,
             f"{field} 必须为非空有界字符串")


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _sample_limit(value):
    _require(type(value) is int and 1 <= value <= MAX_SAMPLES, "max_samples 须为 1..5000")
    return value


def _digest(value, field="sha256"):
    _require(isinstance(value, str) and _HASH.fullmatch(value), f"{field} 必须为小写 SHA256")


def _relative(value):
    _text(value, "相对路径")
    _require("\\" not in value and ":" not in value and "\x00" not in value,
             "路径不得含反斜杠、驱动器、数据流或 NUL")
    posix, windows = PurePosixPath(value), PureWindowsPath(value)
    _require(not posix.is_absolute() and not windows.is_absolute() and not windows.drive,
             "不得使用绝对或外部路径")
    _require(str(posix) == value and all(part not in ("", ".", "..") for part in value.split("/")),
             "路径必须是无 . 或 .. 的规范相对路径")
    for part in posix.parts:
        _require(not any(ord(char) < 32 or char in '<>"|?*' for char in part)
                 and part.rstrip(" .") == part and not PureWindowsPath(part).is_reserved(),
                 "路径含平台别名或保留名称")
    return posix


def _root(path):
    try:
        root = Path(path).resolve(strict=True)
        _require(root.is_dir(), "source_root 必须为现有目录")
        return root
    except OSError as exc:
        raise DatasetError(f"无法访问 source_root: {exc}") from exc


def _inside(root, relative):
    relative = _relative(relative)
    try:
        result = root.joinpath(*relative.parts).resolve(strict=True)
        _require(result.is_relative_to(root) and result.is_file(), "来源越出显式根目录或不是文件")
        return result
    except (OSError, RuntimeError) as exc:
        raise DatasetError(f"来源不存在或无法访问: {relative}") from exc


def _explicit(root, path):
    path = Path(path)
    try:
        resolved = (path if path.is_absolute() else root / path).resolve(strict=True)
        _require(resolved.is_relative_to(root), "显式清单必须位于 source_root 内")
        relative = resolved.relative_to(root).as_posix()
        return _inside(root, relative), relative
    except (OSError, RuntimeError, ValueError) as exc:
        raise DatasetError(f"清单路径无效: {path}") from exc


def _bounded_bytes(path, limit):
    try:
        _require(path.is_file() and 0 < path.stat().st_size <= limit, f"文件为空或超过 {limit} 字节: {path.name}")
        with path.open("rb") as handle:
            payload = handle.read(limit + 1)
        _require(0 < len(payload) <= limit, f"读取期间文件超过边界: {path.name}")
        return payload
    except OSError as exc:
        raise DatasetError(f"无法读取文件: {path.name}") from exc


def _json_pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f"JSON 键重复: {key}")
        result[key] = value
    return result


def _json_parse(payload):
    def invalid_constant(value):
        raise DatasetError(f"JSON 不接受 {value}")
    try:
        return json.loads(payload, object_pairs_hook=_json_pairs, parse_constant=invalid_constant)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise DatasetError(f"JSON 无效: {exc}") from exc


def _json_file(path):
    _require(path.suffix.casefold() == ".json", "清单必须为 .json，不加载 Python 配置")
    return _json_parse(_bounded_bytes(path, MAX_MANIFEST_BYTES))


def _json_bytes(document):
    try:
        payload = json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
        _require(len(payload) <= MAX_MANIFEST_BYTES, "清单超过 8MiB")
        return payload
    except (TypeError, ValueError, RecursionError) as exc:
        raise DatasetError(f"数据必须为有界 JSON: {exc}") from exc


def _image_header(payload):
    """解码前检查尺寸、格式及 PNG 完整性，避免解码器按恶意头分配大图。"""
    if payload.startswith(b"\x89PNG\r\n\x1a\n"):
        offset, width, height, ended, seen_data = 8, None, None, False, False
        while offset + 12 <= len(payload):
            length = struct.unpack_from(">I", payload, offset)[0]
            kind = payload[offset + 4:offset + 8]
            end = offset + 12 + length
            _require(end <= len(payload), "PNG 块截断")
            content = memoryview(payload)[offset + 8:offset + 8 + length]
            crc = zlib.crc32(content, zlib.crc32(kind)) & 0xffffffff
            _require(crc == struct.unpack_from(">I", payload, end - 4)[0], "PNG 校验失败")
            if width is None:
                _require(kind == b"IHDR" and length == 13, "PNG 缺少 IHDR")
                width, height, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", content)
                _require(depth == 8 and color in (0, 2, 3, 4, 6) and compression == filtering == 0
                         and interlace in (0, 1), "仅接受 8 位常规 PNG")
                _check_dimensions(width, height)
            elif kind == b"IHDR":
                raise DatasetError("PNG 存在重复 IHDR")
            _require(kind not in (b"acTL", b"fcTL", b"fdAT"), "不接受动画 PNG")
            _require(kind not in (b"zTXt", b"iTXt", b"iCCP"), "不接受带压缩元数据的 PNG")
            seen_data |= kind == b"IDAT"
            if kind == b"IEND":
                _require(length == 0 and end == len(payload), "PNG 尾部无效")
                ended = True
                break
            offset = end
        _require(ended and seen_data, "PNG 缺少图像数据或结束块")
        return width, height, "png"
    _require(payload.startswith(b"\xff\xd8") and payload.endswith(b"\xff\xd9"), "只接受完整 PNG/JPEG")
    offset, size, in_scan, seen_scan = 2, None, False, False
    while offset < len(payload):
        if in_scan:
            offset = payload.find(b"\xff", offset)
            _require(offset >= 0, "JPEG 扫描数据截断")
        _require(payload[offset] == 255, "JPEG 标记无效")
        while offset < len(payload) and payload[offset] == 255:
            offset += 1
        _require(offset < len(payload), "JPEG 头截断")
        marker = payload[offset]
        offset += 1
        if in_scan and (marker == 0 or 0xd0 <= marker <= 0xd7):
            continue
        in_scan = False
        if marker == 0xd9:
            _require(size is not None and seen_scan and offset == len(payload), "JPEG 尾部无效")
            return *size, "jpg"
        _require(marker not in (0, 0xd8) and not 0xd0 <= marker <= 0xd7, "JPEG 标记无效")
        if marker == 0x01:
            continue
        _require(offset + 2 <= len(payload), "JPEG 长度截断")
        length = struct.unpack_from(">H", payload, offset)[0]
        _require(length >= 2 and offset + length <= len(payload), "JPEG 块截断")
        if marker in (0xc0, 0xc1, 0xc2):
            _require(size is None and length >= 8 and payload[offset + 2] == 8, "仅接受单幅 8 位 JPEG")
            height, width = struct.unpack_from(">HH", payload, offset + 3)
            channels = payload[offset + 7]
            _require(channels in (1, 3) and length == 8 + 3 * channels, "JPEG 通道数无效")
            _check_dimensions(width, height)
            size = (width, height)
        _require(marker not in (0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf, 0xdc),
                 "不支持此 JPEG 编码或动态尺寸")
        if marker == 0xda:
            _require(size is not None, "JPEG 扫描前缺少尺寸")
            in_scan, seen_scan = True, True
        offset += length
    raise DatasetError("JPEG 图像结束标记缺失")


def _check_dimensions(width, height):
    _require(type(width) is int and type(height) is int and 0 < width <= 4096 and 0 < height <= 4096
             and width * height <= MAX_PIXELS, "图像尺寸超过 1920×1080 像素预算")


def _image(path):
    payload = _bounded_bytes(path, MAX_IMAGE_BYTES)
    width, height, extension = _image_header(payload)
    _require(path.suffix.casefold() in (".png", ".jpg", ".jpeg"), "源图扩展名必须为 PNG/JPEG")
    _require((path.suffix.casefold() == ".png") == (extension == "png"), "图像格式与扩展名不一致")
    import cv2
    import numpy as np
    try:
        image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error as exc:
        raise DatasetError(f"图像解码失败: {path.name}") from exc
    _require(image is not None and image.dtype == np.uint8 and image.shape == (height, width, 3),
             f"图像损坏或解码尺寸不一致: {path.name}")
    return payload, image, extension


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _pixels(image):
    return _sha(struct.pack(">II", image.shape[1], image.shape[0]) + image.tobytes(order="C"))


def _phash(image):
    import cv2
    import numpy as np
    small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
    values = cv2.dct(small.astype(np.float32))[:8, :8].flatten()
    median = float(np.median(values[1:]))
    bits = 0
    for value in values:
        bits = bits << 1 | int(value > median)
    return f"{bits:016x}"


def _roi(value, size):
    _require(isinstance(value, list) and len(value) == 4 and all(type(x) is int for x in value),
             "roi 必须为整数 [x,y,w,h]")
    x, y, width, height = value
    _require(x >= 0 and y >= 0 and width > 0 and height > 0 and x + width <= size[0]
             and y + height <= size[1], "roi 越出源图或面积为空")
    return value


def _crop(image, roi):
    x, y, width, height = roi
    return image[y:y + height, x:x + width].copy()


def _manifest_path(path):
    path = Path(path)
    if path.is_dir():
        path = path / "manifest.json"
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise DatasetError("数据集清单不存在") from exc
    _require(resolved.is_relative_to(path.parent.resolve()), "清单链接越出指定目录")
    _require(resolved.is_file() and resolved.suffix.casefold() == ".json", "数据集路径必须为 JSON 或目录")
    return resolved


def _classes(document):
    classes = document.get("classes")
    _require(isinstance(classes, list) and len(classes) <= MAX_SAMPLES, "classes 必须为有界列表")
    result = {}
    for item in classes:
        _require(isinstance(item, dict), "class 必须为对象")
        _text(item.get("id"), "class.id")
        _text(item.get("name"), "class.name")
        _require(item.get("kind") in ("positive", "background", "other"), "class.kind 无效")
        _require(item["id"] not in result, "class.id 重复")
        result[item["id"]] = item
    return result


def _check_label(sample, classes):
    label = sample.get("label")
    _require(isinstance(label, dict) and set(("class_id", "status", "visibility", "provenance")) <= label.keys(),
             "label 缺少必需字段")
    status, visibility, class_id = label["status"], label["visibility"], label["class_id"]
    _require(status in STATUSES and visibility in VISIBILITIES, "标签状态或可见性无效")
    _require(class_id is None or isinstance(class_id, str) and class_id in classes, "标签引用未知 class_id")
    provenance = label["provenance"]
    _require(isinstance(provenance, dict), "label.provenance 必须为对象")
    if status == "pending":
        _require(class_id is None and not sample["annotation_complete"], "pending 不得成为完整标注或训练标签")
    if status in ("user_confirmed", "reviewed"):
        for key in ("reviewer", "reviewed_at", "evidence"):
            _text(provenance.get(key), "label.provenance." + key)
        _require(type(provenance.get("identity_confirmed")) is bool, "人工复核须显式记录 identity_confirmed")
        if class_id is not None:
            _require(provenance["identity_confirmed"], "identity_confirmed=false 不得成为类别真值")
    if status == "synthetic":
        _require(sample["synthetic"], "synthetic 标签须对应合成样本")
        _text(provenance.get("generator"), "synthetic.provenance.generator")
    if sample["synthetic"]:
        _require(sample["split"] not in ("validation", "test"), "合成或增强样本不得进入独立 validation/test")
        _require(status not in ("user_confirmed", "reviewed"), "合成图不得伪装成人工真实样本")
    if class_id is not None:
        kind = classes[class_id]["kind"]
        if kind == "positive":
            _require(visibility in ("visible", "partial"), "正类必须有可见或部分可见证据")
        if kind == "background":
            _require(visibility == "absent" and sample["annotation_complete"]
                     and provenance.get("review_scope") == "roi", "背景负例须显式完整复核该 ROI，缺标不代表背景")


def _check_sample(sample, classes):
    _require(isinstance(sample, dict), "sample 必须为对象")
    for key in ("id", "group_id"):
        _text(sample.get(key), key)
    _require(sample.get("split") in SPLITS, "split 无效")
    _require(type(sample.get("annotation_complete")) is bool and type(sample.get("synthetic")) is bool,
             "annotation_complete/synthetic 必须为布尔值")
    source = sample.get("source")
    _require(isinstance(source, dict), "source 必须为对象")
    _relative(source.get("path"))
    _digest(source.get("sha256"))
    _require("frame_id" in source and (source["frame_id"] is None
             or type(source["frame_id"]) is int and source["frame_id"].bit_length() <= 64
             or isinstance(source["frame_id"], str) and 0 < len(source["frame_id"]) <= 1024), "frame_id 无效或缺失")
    _require("captured_at" in source and (source["captured_at"] is None or _finite(source["captured_at"])),
             "captured_at 必须为原始有限数值或 null")
    _text(source.get("clock_domain"), "clock_domain")
    size = source.get("size")
    _require(isinstance(size, list) and len(size) == 2, "source.size 必须为 [w,h]")
    _check_dimensions(*size)
    _require(source.get("scope") in ("full_frame", "crop"), "source.scope 无效")
    if "split" in source:
        _require(source["split"] in SPLITS and source["split"] == sample["split"],
                 "source.split 与样本 split 元数据冲突")
    for key in ("capture_time_unix", "observed_at"):
        if key in source:
            _require(source[key] is None or _finite(source[key]), f"{key} 必须保持原始有限数值或 null")
    if "observed_clock_domain" in source:
        _text(source["observed_clock_domain"], "observed_clock_domain")
    if "kind" in source:
        _text(source["kind"], "source.kind")
    for key in ("pixel_sha256", "original_frame_sha256", "import_manifest_sha256"):
        if key in source:
            _digest(source[key], key)
    if "sequence" in source:
        _require(source["sequence"] is None or type(source["sequence"]) is int and source["sequence"] >= 0,
                 "sequence 必须为非负整数或 null")
    for key in ("run_id", "route_id", "session_id", "encounter_id", "burst_id", "duplicate_cluster"):
        if key in source:
            _text(source[key], "source." + key, nullable=True)
        if key in sample:
            _text(sample[key], key, nullable=True)
    _roi(sample.get("roi"), size)
    parents = sample.get("parents")
    _require(isinstance(parents, list) and len(parents) <= MAX_SAMPLES, "parents 必须为哈希列表")
    for parent in parents:
        _digest(parent, "parent")
    _require(len(set(parents)) == len(parents), "parents 不得重复")
    if sample.get("augmentation") is not None or source.get("kind") == "augmentation":
        _require(parents and sample["synthetic"] and sample["split"] == "train",
                 "增强须记录父级哈希，且只能从已分组 train 生成")
    _check_label(sample, classes)
    for key, pattern in (("pixel_sha256", _HASH), ("phash", _PHASH)):
        if key in sample:
            _require(isinstance(sample[key], str) and pattern.fullmatch(sample[key]), f"{key} 无效")
    original = source.get("original_frame")
    if original is not None:
        _require(isinstance(original, dict), "original_frame 必须为对象")
        frame_size, origin = original.get("size"), original.get("crop_origin")
        _require(isinstance(frame_size, list) and len(frame_size) == 2, "原帧尺寸无效")
        _check_dimensions(*frame_size)
        _require(isinstance(origin, list) and len(origin) == 2, "原帧 crop_origin 无效")
        _roi(origin + size, frame_size)
    crop = sample.get("crop")
    if crop is not None:
        _require(isinstance(crop, dict), "crop 必须为对象")
        _relative(crop.get("path"))
        _digest(crop.get("sha256"), "crop.sha256")
        _require(crop.get("transform") == {"kind": "crop", "roi": sample["roi"], "source_sha256": source["sha256"]},
                 "crop.transform 与来源或 ROI 不一致")


def _components(samples, computed=None):
    """并查集同时连接哈希/父级、会话、显式 burst 和人工重复簇。"""
    parent = list(range(len(samples)))
    seen = {}

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index, sample in enumerate(samples):
        source = sample["source"]
        hashes = [source["sha256"], *sample["parents"]]
        for item in (source.get("pixel_sha256"), source.get("original_frame_sha256"),
                     sample.get("pixel_sha256"), sample.get("crop", {}).get("sha256")):
            if item:
                hashes.append(item)
        if computed and sample["id"] in computed:
            hashes.extend(computed[sample["id"]][key] for key in ("source_pixels", "crop_pixels"))
        tokens = [("hash", item) for item in hashes] + [("group", sample["group_id"])]
        for key in ("run_id", "session_id", "encounter_id", "burst_id", "duplicate_cluster"):
            for container in (source, sample):
                if container.get(key):
                    tokens.append((key, container[key]))
        session = source.get("session_id") or source.get("run_id")
        if session and source.get("frame_id") is not None:
            tokens.append(("frame", session, type(source["frame_id"]).__name__, source["frame_id"]))
        for token in tokens:
            if token in seen:
                parent[find(index)] = find(seen[token])
            else:
                seen[token] = index
    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[find(index)].append(sample)
    return list(groups.values())


def _near_duplicates(samples, computed=None):
    warnings, previous = [], {}
    for sample in samples:
        info = (computed or {}).get(sample["id"], {})
        value = info.get("phash", sample.get("phash"))
        if value is None:
            continue
        signature = int(value, 16)
        pixels = info.get("crop_pixels", sample.get("pixel_sha256"))
        for other, (other_id, other_pixels) in previous.items():
            if pixels and pixels == other_pixels:
                continue
            distance = (signature ^ other).bit_count()
            if distance <= 4:
                warnings.append({"code": "near_duplicate", "samples": [other_id, sample["id"]],
                                 "hamming_distance": distance,
                                 "message": "pHash 相似只提示人工复核；完全相同像素/哈希或显式簇才强制合组"})
                if len(warnings) >= 100:
                    warnings.append({"code": "near_duplicate_report_capped", "message": "近重复警告最多展示 100 对"})
                    return warnings
        previous.setdefault(signature, (sample["id"], pixels))
    return warnings


def _statistics(document, groups):
    samples = document["samples"]
    counts = {
        "samples": len(samples), "independent_groups": len(groups),
        "by_label": dict(Counter(sample["label"]["class_id"] or "<unlabeled>" for sample in samples)),
        "by_review": dict(Counter(sample["label"]["status"] for sample in samples)),
        "by_source": dict(Counter(sample["source"].get("kind", sample["source"]["scope"]) for sample in samples)),
        "by_source_manifest": dict(Counter(sample["source"].get("import_manifest_sha256", "<unspecified>") for sample in samples)),
        "unique_source_images": len({sample["source"]["sha256"] for sample in samples}),
        "by_visibility": dict(Counter(sample["label"]["visibility"] for sample in samples)),
        "by_group": dict(Counter(sample["group_id"] for sample in samples)),
        "by_split": dict(Counter(sample["split"] for sample in samples)),
    }
    independent = {item["id"]: set() for item in document["classes"] if item["kind"] == "positive"}
    coverage = {key: set() for key in independent}
    for index, group in enumerate(groups):
        for sample in group:
            label = sample["label"]
            if (label["class_id"] in independent and label["status"] in ("user_confirmed", "reviewed")
                    and label["provenance"].get("identity_confirmed") is True and not sample["synthetic"]):
                independent[label["class_id"]].add(index)
                if sample["split"] != "unassigned":
                    coverage[label["class_id"]].add(sample["split"])
    feasibility = {key: {"independent_positive_groups": len(values),
                         "train_validation_test_possible": len(values) >= 3,
                         "assigned_positive_splits": sorted(coverage[key])}
                   for key, values in independent.items()}
    return counts, {"train_validation_test_possible": len(groups) >= 3, "per_class": feasibility}


def validate_dataset(path_or_document, verify=True, *, root=None, max_samples=MAX_SAMPLES):
    """返回 {ok,errors,warnings,counts,feasibility}；不写盘。字典核验文件时须给 root。"""
    result = {"ok": False, "errors": [], "warnings": [], "counts": {}, "feasibility": {}}
    try:
        _sample_limit(max_samples)
        if isinstance(path_or_document, dict):
            document = path_or_document
            asset_root = _root(root) if root is not None else None
        else:
            manifest = _manifest_path(path_or_document)
            document, asset_root = _json_file(manifest), manifest.parent
        _require(isinstance(document, dict) and type(document.get("schema")) is int and document["schema"] == 1,
                 "只支持 schema=1")
        _require(document.get("roots") == {"source": "."}, "roots 必须严格为 {source:'.'}；源图相对清单根目录")
        _text(document.get("dataset_id"), "dataset_id")
        _json_bytes(document)
        classes = _classes(document)
        samples = document.get("samples")
        _require(isinstance(samples, list) and len(samples) <= max_samples, "samples 超过数量边界或不是列表")
        identities, paths = set(), {}
        for sample in samples:
            _check_sample(sample, classes)
            _require(sample["id"] not in identities, "sample.id 重复")
            identities.add(sample["id"])
            for asset in (sample["source"], sample.get("crop")):
                if asset is not None:
                    _require(paths.get(asset["path"], asset["sha256"]) == asset["sha256"], "同路径声明了不同哈希")
                    paths[asset["path"]] = asset["sha256"]
                    if asset_root is not None:
                        _inside(asset_root, asset["path"])
        computed = {}
        if verify:
            _require(asset_root is not None, "verify=True 核验字典时必须显式提供 root")
            for sample in samples:
                source = sample["source"]
                payload, image, _ = _image(_inside(asset_root, source["path"]))
                _require(_sha(payload) == source["sha256"], f"源图 SHA256 不符: {sample['id']}")
                _require(list(image.shape[1::-1]) == source["size"], "源图尺寸不符")
                crop = _crop(image, sample["roi"])
                source_pixels, crop_pixels, phash = _pixels(image), _pixels(crop), _phash(crop)
                _require(source.get("pixel_sha256", source_pixels) == source_pixels, "源图像素哈希不符")
                _require(sample.get("pixel_sha256", crop_pixels) == crop_pixels, "裁剪像素哈希不符")
                _require(sample.get("phash", phash) == phash, "pHash 与裁剪不符")
                if sample.get("crop") is not None:
                    payload_crop, stored_crop, _ = _image(_inside(asset_root, sample["crop"]["path"]))
                    _require(_sha(payload_crop) == sample["crop"]["sha256"] and _pixels(stored_crop) == crop_pixels,
                             "缓存裁剪不是声明源图与 ROI 的精确结果")
                computed[sample["id"]] = {"source_pixels": source_pixels, "crop_pixels": crop_pixels, "phash": phash}
                del payload, image, crop
        groups = _components(samples, computed)
        for group in groups:
            assigned = {sample["split"] for sample in group} - {"unassigned"}
            _require(len(assigned) <= 1, "split 冲突：同源帧、血缘、会话或重复组跨越多个 split: "
                     + ",".join(sample["id"] for sample in group[:8]))
        result["counts"], result["feasibility"] = _statistics(document, groups)
        if len(groups) < 3:
            result["warnings"].append({"code": "insufficient_independent_groups", "groups": len(groups),
                                       "message": "独立组少于 3，无法提供独立 train/validation/test"})
        for class_id, info in result["feasibility"]["per_class"].items():
            if not info["train_validation_test_possible"]:
                result["warnings"].append({"code": "insufficient_positive_groups", "class_id": class_id,
                                           "groups": info["independent_positive_groups"],
                                           "message": "正类独立组不足，不能宣称独立正例测试"})
        result["warnings"].extend(_near_duplicates(samples, computed))
        result["ok"] = True
    except (DatasetError, OSError, TypeError, KeyError, OverflowError) as exc:
        result["errors"].append({"code": "invalid_dataset", "message": str(exc)})
    return result


def _valid(document, *, root=None, verify=False, max_samples=MAX_SAMPLES):
    report = validate_dataset(document, verify=verify, root=root, max_samples=max_samples)
    if not report["ok"]:
        raise DatasetError("; ".join(error["message"] for error in report["errors"]))
    return report


def read_dataset(path, verify=True):
    """返回独立 JSON 字典；默认核验所有哈希、实际图像、裁剪及分组泄漏。"""
    manifest = _manifest_path(path)
    document = _json_file(manifest)
    _valid(document, root=manifest.parent, verify=verify)
    return document


def load_sample(dataset_path, sample):
    """按 id 或清单中的完整 sample 返回 BGR uint8 ROI；不信任外来 sample 字典。"""
    manifest = _manifest_path(dataset_path)
    document = read_dataset(manifest, verify=False)
    sample_id = sample.get("id") if isinstance(sample, dict) else sample
    record = next((item for item in document["samples"] if item["id"] == sample_id), None)
    _require(record is not None and (not isinstance(sample, dict) or sample == record), "sample 不属于此清单")
    source = record["source"]
    payload, image, _ = _image(_inside(manifest.parent, source["path"]))
    _require(_sha(payload) == source["sha256"] and list(image.shape[1::-1]) == source["size"], "源图哈希或尺寸不符")
    result = _crop(image, record["roi"])
    _require(record.get("pixel_sha256", _pixels(result)) == _pixels(result), "裁剪像素哈希不符")
    return result


def split_dataset(document, seed):
    """先合并血缘再分组；保留已有分配，冲突报错；一组只给 train，两组不造 test。"""
    _require(type(seed) is int, "seed 必须为整数")
    _valid(document)
    result = deepcopy(document)
    groups = _components(result["samples"])
    groups.sort(key=lambda group: _sha((str(seed) + "\0" + "\0".join(sorted(sample["id"] for sample in group))).encode()))
    targets = {"train": max(1, len(groups) - 2 * max(1, round(len(groups) * .15))) if groups else 0,
               "validation": max(1, round(len(groups) * .15)) if len(groups) >= 2 else 0,
               "test": max(1, round(len(groups) * .15)) if len(groups) >= 3 else 0}
    assigned_counts = Counter()
    for group in groups:
        assigned = {sample["split"] for sample in group} - {"unassigned"}
        if assigned:
            assigned_counts[next(iter(assigned))] += 1
    for group in groups:
        assigned = {sample["split"] for sample in group} - {"unassigned"}
        if assigned:
            chosen = next(iter(assigned))
        elif any(sample["synthetic"] for sample in group):
            chosen = "train"
            assigned_counts[chosen] += 1
        else:
            chosen = max((name for name in SPLITS[:3] if targets[name]),
                         key=lambda name: (targets[name] - assigned_counts[name], -SPLITS.index(name)))
            assigned_counts[chosen] += 1
        canonical_group = min(sample["group_id"] for sample in group)
        for sample in group:
            sample["split"] = chosen
            sample["group_id"] = canonical_group
            if "split" in sample["source"]:
                sample["source"]["split"] = chosen
    report = _valid(result)
    result["split_metadata"] = {"seed": seed, "ratios": {"train": .7, "validation": .15, "test": .15},
                                "independent_groups": len(groups), "feasibility": report["feasibility"],
                                "warnings": report["warnings"], "split_before_augmentation": True}
    return result


def _new_output(output, readonly_roots=()):
    target = Path(output).absolute()
    _relative(target.name)
    for component in (*target.parts, *target.resolve().parts):
        normalized = component.rstrip(" .").casefold().replace("_", "").replace("-", "")
        _require(normalized not in _PROTECTED, "输出不得位于用户 configs/checkpoints/logs/cache/special outputs")
    resolved = target.resolve()
    _require(not any(resolved.is_relative_to(_root(root)) for root in readonly_roots), "输出不得写入只读来源根目录")
    _require(target.parent.is_dir(), "输出父目录必须已存在；output 本身必须为全新目录")
    try:
        target.mkdir(exist_ok=False)
    except OSError as exc:
        raise DatasetError("输出目录已存在或无法独占创建") from exc
    return target.resolve()


class _Writer:
    def __init__(self, output, readonly_roots, max_output_bytes):
        _require(type(max_output_bytes) is int and 1 <= max_output_bytes <= MAX_OUTPUT_BYTES,
                 "max_output_bytes 须为正数且不超过 1GiB")
        self.root = _new_output(output, readonly_roots)
        self.remaining = max_output_bytes
        self.written = set()

    def write(self, relative, payload):
        _relative(relative)
        _require(relative not in self.written, "不得重复写入文件")
        _require(len(payload) <= self.remaining, "输出超过总字节预算；未写清单的部分目录不算完成数据集")
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            _require(handle.write(payload) == len(payload), "输出文件未写完整")
        self.remaining -= len(payload)
        self.written.add(relative)


def _encode(image):
    import cv2
    success, encoded = cv2.imencode(".png", image)
    _require(success and 0 < encoded.nbytes <= MAX_IMAGE_BYTES, "PNG 编码失败或超过边界")
    return encoded.tobytes()


def export_dataset(document, source_root, output, *, max_samples=MAX_SAMPLES, max_output_bytes=MAX_OUTPUT_BYTES):
    """源文件只读；全帧按内容哈希复制一次，同时保存精确 ROI 裁剪与变换。"""
    source_root = _root(source_root)
    _valid(document, root=source_root, max_samples=max_samples)
    result = deepcopy(document)
    writer = _Writer(output, (source_root,), max_output_bytes)
    for sample in result["samples"]:
        source = sample["source"]
        payload, image, extension = _image(_inside(source_root, source["path"]))
        _require(_sha(payload) == source["sha256"] and list(image.shape[1::-1]) == source["size"], "源图哈希或尺寸不符")
        source_pixels = _pixels(image)
        _require(source.get("pixel_sha256", source_pixels) == source_pixels, "源图像素哈希不符")
        source["path"] = f"sources/{source['sha256']}.{extension}"
        source["pixel_sha256"] = source_pixels
        if source["path"] not in writer.written:
            writer.write(source["path"], payload)
        crop = _crop(image, sample["roi"])
        crop_pixels, phash = _pixels(crop), _phash(crop)
        _require(sample.get("pixel_sha256", crop_pixels) == crop_pixels and sample.get("phash", phash) == phash,
                 "导出前裁剪哈希与来源不符")
        if sample.get("crop") is not None:
            stored_payload, stored_crop, _ = _image(_inside(source_root, sample["crop"]["path"]))
            _require(_sha(stored_payload) == sample["crop"]["sha256"] and _pixels(stored_crop) == crop_pixels,
                     "导出前已有裁剪与 ROI 不符")
            del stored_payload, stored_crop
        crop_payload = _encode(crop)
        crop_hash = _sha(crop_payload)
        sample["pixel_sha256"], sample["phash"] = crop_pixels, phash
        crop_path = f"crops/{crop_hash}.png"
        if crop_path not in writer.written:
            writer.write(crop_path, crop_payload)
        sample["crop"] = {"path": crop_path, "sha256": crop_hash,
                          "transform": {"kind": "crop", "roi": list(sample["roi"]), "source_sha256": source["sha256"]}}
        del payload, image, crop, crop_payload
    _valid(result, root=writer.root)
    writer.write("manifest.json", _json_bytes(result))
    return result


def _pending(kind, manifest_hash):
    return {"class_id": None, "status": "pending", "visibility": "unknown",
            "provenance": {"kind": kind, "manifest_sha256": manifest_hash, "identity_confirmed": False}}


def _new_document():
    return {"schema": 1, "dataset_id": "dataset-" + uuid4().hex,
            "created_at": datetime.now(timezone.utc).isoformat(), "roots": {"source": "."},
            "classes": [], "samples": [], "imports": [], "import_diagnostics": []}


def _source_sample(root, manifest, manifest_hash, name, *, sample_id, kind, record, roi=None,
                   scope="full_frame", clock_domain="unknown", captured_at=None, frame_id=None,
                   session=None, synthetic=False):
    _relative(name)
    original_path = (manifest.parent.relative_to(root) / name).as_posix()
    path = _inside(root, original_path)
    payload, image, _ = _image(path)
    size = list(image.shape[1::-1])
    roi = list(roi) if roi is not None else [0, 0, *size]
    _roi(roi, size)
    source = {"path": original_path, "sha256": _sha(payload), "pixel_sha256": _pixels(image),
              "frame_id": frame_id, "captured_at": captured_at, "clock_domain": clock_domain,
              "size": size, "scope": scope, "kind": kind, "original_path": original_path,
              "import_manifest_sha256": manifest_hash, "metadata": deepcopy(record),
              "session_id": session or "import-" + manifest_hash}
    for key in ("sequence", "run_id", "route_id", "encounter_id", "burst_id", "duplicate_cluster",
                "capture_time_unix", "capture_time_basis", "original_frame_sha256"):
        if key in record:
            source[key] = record[key]
    crop_image = _crop(image, roi)
    result = {"id": sample_id, "group_id": "import-" + manifest_hash, "split": "unassigned", "source": source,
              "roi": roi, "label": _pending(kind, manifest_hash), "parents": [],
              "annotation_complete": False, "synthetic": synthetic,
              "pixel_sha256": _pixels(crop_image), "phash": _phash(crop_image)}
    return result


def _apply_review(document, review, *, review_sha256):
    _require(isinstance(review, dict) and type(review.get("schema")) is int and review["schema"] == 1,
             "复核文件必须为 schema=1 JSON 对象")
    _require(review.get("dataset_id", document["dataset_id"]) == document["dataset_id"], "复核文件 dataset_id 不匹配")
    result = deepcopy(document)
    existing = {item["id"]: item for item in result["classes"]}
    review_classes = review.get("classes", [])
    _require(isinstance(review_classes, list) and len(review_classes) <= MAX_SAMPLES, "复核 classes 必须为有界列表")
    for item in review_classes:
        _classes({"classes": [item]})
        _require(item["id"] not in existing or item == existing[item["id"]], "复核文件不得改写已有类别定义")
        existing[item["id"]] = item
    result["classes"] = list(existing.values())
    reviews = review.get("reviews")
    _require(isinstance(reviews, list) and len(reviews) <= MAX_SAMPLES, "reviews 必须为有界列表")
    by_id = {sample["id"]: sample for sample in result["samples"]}
    seen = set()
    for row in reviews:
        _require(isinstance(row, dict), "review 必须为对象")
        sample_id = row.get("sample_id")
        _require(isinstance(sample_id, str) and sample_id in by_id and sample_id not in seen,
                 "review sample_id 未知或重复")
        _require(set(row) <= {"sample_id", "roi", "label", "annotation_complete", "source_sha256"},
                 "复核仅允许标签、ROI、完整性和源图哈希，不得暗改来源或 split")
        seen.add(sample_id)
        sample = by_id[sample_id]
        if "source_sha256" in row:
            _require(row["source_sha256"] == sample["source"]["sha256"], "复核源图哈希不匹配")
        _require(isinstance(row.get("label"), dict), "review 缺少 label")
        _require(type(row.get("annotation_complete")) is bool, "review 须明确 annotation_complete")
        sample["label"] = deepcopy(row["label"])
        _require(isinstance(sample["label"].get("provenance"), dict), "复核 provenance 必须为对象")
        sample["label"]["provenance"]["review_file_sha256"] = review_sha256
        sample["annotation_complete"] = row["annotation_complete"]
        if "roi" in row:
            sample["roi"] = deepcopy(row["roi"])
            for key in ("crop", "pixel_sha256", "phash"):
                sample.pop(key, None)
    _valid(result)
    return result


def _review_file(document, path):
    path = Path(path).resolve(strict=True)
    payload = _bounded_bytes(path, MAX_MANIFEST_BYTES)
    _require(path.suffix.casefold() == ".json", "复核文件必须为显式 JSON")
    return _apply_review(document, _json_parse(payload), review_sha256=_sha(payload))


def import_sampler(source, output, *, source_root, label_review=None, max_samples=MAX_SAMPLES,
                   max_output_bytes=MAX_OUTPUT_BYTES):
    """导入显式采样 summary；仅 saved 原帧，无路径/预测推断标签，整轮属于同一组。"""
    root = _root(source_root)
    manifest, relative = _explicit(root, source)
    document = _json_file(manifest)
    _require(isinstance(document, dict) and type(document.get("schema")) is int and document["schema"] == 1,
             "采样 summary schema 无效")
    rows = document.get("frames")
    _require(isinstance(rows, list) and len(rows) <= _sample_limit(max_samples), "采样帧数超过边界")
    manifest_hash = _sha(_bounded_bytes(manifest, MAX_MANIFEST_BYTES))
    result = _new_document()
    result["imports"].append({"kind": "sampler", "path": relative, "sha256": manifest_hash,
                              "metadata": {key: value for key, value in document.items() if key != "frames"}})
    bounds = document.get("minimap_bounds_xyxy")
    _require(isinstance(bounds, list) and len(bounds) == 4 and all(type(value) is int for value in bounds),
             "采样 summary 必须明确 minimap_bounds_xyxy")
    x, y, right, bottom = bounds
    for position, row in enumerate(rows):
        _require(isinstance(row, dict), "采样帧记录必须为对象")
        index = row.get("index", position)
        _require(type(index) is int and 0 <= index < MAX_SAMPLES, "采样帧 index 无效")
        if row.get("status") != "saved":
            result["import_diagnostics"].append({"index": index, "status": row.get("status"), "code": "frame_not_saved"})
            continue
        sample = _source_sample(root, manifest, manifest_hash, row.get("full_frame"),
                                sample_id=f"sampler-{index + 1:06d}", kind="sampler", record=row,
                                roi=[x, y, right - x, bottom - y],
                                clock_domain=row.get("capture_clock") or document.get("capture_clock") or "unknown",
                                captured_at=row.get("capture_timestamp"), frame_id=row.get("frame_id", row.get("sequence")),
                                session=document.get("session_id"), synthetic=document.get("mode") == "mock")
        if "frame_size" in document:
            _require(sample["source"]["size"] == document["frame_size"], "summary frame_size 与实际原帧不符")
        for key in ("run_id", "route_id", "encounter_id", "burst_id"):
            if document.get(key) is not None:
                sample["source"].setdefault(key, document[key])
        result["samples"].append(sample)
    if label_review is not None:
        result = _review_file(result, label_review)
    return export_dataset(result, root, output, max_samples=max_samples, max_output_bytes=max_output_bytes)


def _jsonl(path, limit):
    _require(path.is_file() and path.stat().st_size <= MAX_MANIFEST_BYTES, "JSONL 超过 8MiB")
    consumed, records = 0, 0
    with path.open("rb") as handle:
        while True:
            line = handle.readline(MAX_MANIFEST_BYTES - consumed + 1)
            if not line:
                break
            consumed += len(line)
            _require(consumed <= MAX_MANIFEST_BYTES, "JSONL 读取超过 8MiB")
            if not line.strip():
                continue
            records += 1
            _require(records <= limit, "JSONL 记录数超过样本边界")
            row = _json_parse(line)
            _require(isinstance(row, dict), "JSONL 每行必须为对象")
            yield records, row


def import_candidates(sources, output, *, source_root, label_review=None, max_samples=MAX_SAMPLES,
                      max_output_bytes=MAX_OUTPUT_BYTES):
    """只读取显式候选 JSONL/失败证据 metadata.json；不扫描目录或推断预测为真值。"""
    root = _root(source_root)
    limit = _sample_limit(max_samples)
    sources = [sources] if isinstance(sources, (str, Path)) else list(sources)
    _require(0 < len(sources) <= limit, "须指定有界清单列表")
    result = _new_document()
    records_seen, total_manifest_bytes, manifests_seen = 0, 0, set()
    for source_path in sources:
        manifest, relative = _explicit(root, source_path)
        _require(relative not in manifests_seen, "显式清单重复")
        manifests_seen.add(relative)
        total_manifest_bytes += manifest.stat().st_size
        _require(total_manifest_bytes <= MAX_MANIFEST_BYTES, "本次显式清单总量超过 8MiB")
        manifest_hash = _sha(_bounded_bytes(manifest, MAX_MANIFEST_BYTES))
        if manifest.suffix.casefold() == ".jsonl":
            result["imports"].append({"kind": "candidates", "path": relative, "sha256": manifest_hash})
            for index, row in _jsonl(manifest, limit - records_seen):
                records_seen += 1
                if not row.get("image"):
                    result["import_diagnostics"].append({"manifest": relative, "record": index, "code": "event_without_image"})
                    continue
                sample = _source_sample(root, manifest, manifest_hash, row["image"],
                                        sample_id=f"candidate-{len(manifests_seen):04d}-{index:06d}", kind="candidate",
                                        record=row, roi=row.get("roi"), scope="crop",
                                        captured_at=row.get("captured_at", row.get("capture_timestamp")),
                                        frame_id=row.get("frame_id"),
                                        clock_domain=row.get("clock_domain") or row.get("capture_clock") or "unknown",
                                        session=row.get("session_id"))
                if "timestamp" in row:
                    sample["source"]["observed_at"] = row["timestamp"]
                    sample["source"]["observed_clock_domain"] = row.get("timestamp_clock") or "unknown"
                if "crop_origin" in row or "frame_size" in row:
                    _require("crop_origin" in row and "frame_size" in row, "候选必须同时提供原帧尺寸与裁剪偏移")
                    sample["source"]["original_frame"] = {"size": row["frame_size"], "crop_origin": row["crop_origin"]}
                result["samples"].append(sample)
        else:
            data = _json_file(manifest)
            _require(isinstance(data, dict) and data.get("schema") == "patrol_failure_evidence"
                     and data.get("schema_version") == 1, "仅支持候选 JSONL 或 patrol_failure_evidence schema_version=1")
            frames = data.get("frames")
            _require(isinstance(frames, dict) and len(frames) <= limit - records_seen, "失败帧记录超界或无效")
            result["imports"].append({"kind": "failure", "path": relative, "sha256": manifest_hash,
                                      "metadata": {key: value for key, value in data.items() if key != "frames"}})
            context = data.get("context") or {}
            _require(isinstance(context, dict), "失败 context 无效")
            for index, (kind, row) in enumerate(frames.items(), 1):
                records_seen += 1
                _require(isinstance(row, dict), "失败帧必须为对象")
                if not row.get("available") or not row.get("image"):
                    result["import_diagnostics"].append({"manifest": relative, "slot": kind,
                                                        "code": "failure_frame_unavailable", "missing": row.get("missing", [])})
                    continue
                sample = _source_sample(root, manifest, manifest_hash, row["image"],
                                        sample_id=f"failure-{len(manifests_seen):04d}-{index:06d}", kind="failure",
                                        record=row, roi=row.get("roi"), captured_at=row.get("captured_at"),
                                        frame_id=row.get("frame_id"),
                                        clock_domain=row.get("clock_domain") or data.get("clock_domain") or "caller_clock",
                                        session=context.get("session_id"))
                if row.get("png_sha256") is not None:
                    _require(row["png_sha256"] == sample["source"]["sha256"], "失败证据 PNG 哈希不匹配")
                for key, source_key in (("run", "run_id"), ("route_id", "route_id"), ("encounter_id", "encounter_id")):
                    if context.get(key) is not None:
                        sample["source"][source_key] = str(context[key])
                result["samples"].append(sample)
    if label_review is not None:
        result = _review_file(result, label_review)
    return export_dataset(result, root, output, max_samples=limit, max_output_bytes=max_output_bytes)


def apply_labels(dataset_path, review_path, output, *, max_output_bytes=MAX_OUTPUT_BYTES):
    """仅显式复核文件可更新标签；创建自包含新数据集，原数据集与复核文件均只读。"""
    manifest = _manifest_path(dataset_path)
    document = read_dataset(manifest)
    result = _review_file(document, review_path)
    result["parent_dataset_id"] = document["dataset_id"]
    result["dataset_id"] = "dataset-" + uuid4().hex
    result["created_at"] = datetime.now(timezone.utc).isoformat()
    return export_dataset(result, manifest.parent, output, max_output_bytes=max_output_bytes)


def review_sheet(dataset_path, output, *, max_output_bytes=MAX_OUTPUT_BYTES):
    """按清单顺序分页绘制源图 bbox/ROI/样本 ID；不依赖 glob 或文件名标签。"""
    manifest = _manifest_path(dataset_path)
    document = read_dataset(manifest)
    writer = _Writer(output, (manifest.parent,), max_output_bytes)
    import cv2
    import numpy as np
    index = {"schema": 1, "dataset_id": document["dataset_id"], "pages": [], "samples": []}
    rows_per_page, columns, tile_width, tile_height = 4, 4, 320, 240
    page_size = rows_per_page * columns
    for start in range(0, len(document["samples"]), page_size):
        records = document["samples"][start:start + page_size]
        sheet = np.full((math.ceil(len(records) / columns) * tile_height, columns * tile_width, 3), 24, np.uint8)
        filename = f"sheet-{start // page_size + 1:04d}.png"
        for offset, sample in enumerate(records):
            source = sample["source"]
            payload, image, _ = _image(_inside(manifest.parent, source["path"]))
            _require(_sha(payload) == source["sha256"], "绘制时源图已改变")
            x, y, width, height = sample["roi"]
            roi_image = _crop(image, sample["roi"])
            cv2.rectangle(image, (x, y), (x + width - 1, y + height - 1), (0, 210, 255), 1)
            scale = min(186 / image.shape[1], 158 / image.shape[0])
            preview = cv2.resize(image, (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
                                 interpolation=cv2.INTER_AREA)
            crop_scale = min(112 / roi_image.shape[1], 158 / roi_image.shape[0])
            zoom = cv2.resize(roi_image, (max(1, round(roi_image.shape[1] * crop_scale)),
                                         max(1, round(roi_image.shape[0] * crop_scale))), interpolation=cv2.INTER_NEAREST)
            left, top = offset % columns * tile_width, offset // columns * tile_height
            sheet[top + 5:top + 5 + preview.shape[0], left + 6:left + 6 + preview.shape[1]] = preview
            sheet[top + 5:top + 5 + zoom.shape[0], left + 202:left + 202 + zoom.shape[1]] = zoom
            lines = (sample["id"], f"{sample['label']['status']} / {sample['label']['class_id'] or 'unlabeled'}",
                     f"{sample['label']['visibility']} roi={x},{y},{width},{height}")
            for line, text in enumerate(lines):
                cv2.putText(sheet, text[:48], (left + 6, top + 183 + line * 20), cv2.FONT_HERSHEY_SIMPLEX,
                            .42, (235, 235, 235), 1, cv2.LINE_AA)
            index["samples"].append({"sample_id": sample["id"], "page": filename, "tile": offset,
                                     "source_sha256": source["sha256"], "roi": sample["roi"], "label": sample["label"]})
        writer.write(filename, _encode(sheet))
        index["pages"].append(filename)
    template = {"schema": 1, "dataset_id": document["dataset_id"], "classes": document["classes"],
                "reviews": [{"sample_id": sample["id"], "source_sha256": sample["source"]["sha256"],
                             "roi": sample["roi"], "label": sample["label"],
                             "annotation_complete": sample["annotation_complete"]} for sample in document["samples"]]}
    writer.write("review-sheet.json", _json_bytes(index))
    writer.write("labels-template.json", _json_bytes(template))
    return index
