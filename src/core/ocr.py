"""自研 OCR 文字识别引擎（支持 PP-OCRv5 与 OpenVINO 加速）。"""
from __future__ import annotations

import re
import os
import threading
from pathlib import Path

import numpy as np

from src.core.file_util import read_json_file
from src.core.geometry import Box, sort_boxes
from src.core.logger import Logger

logger = Logger.get_logger(__name__)


class OCREngine:
    """包装 ONNX / OpenVINO PP-OCRv5，并内置模糊字符混淆容错。"""

    def __init__(self, assets_dir: str = "assets", model_dir: str | Path | None = None):
        self.assets_dir = Path(assets_dir)
        explicit = model_dir or os.environ.get("SKIBO_OCR_MODEL_DIR")
        self.model_dir = Path(explicit).expanduser().resolve() if explicit else None
        self._char_confusion: dict[str, tuple[str, ...]] = {}
        self._ocr_model = None
        self._initialized = False
        # 发行包的检测 / 识别器有可变推理状态；初始化、重试与推理共用锁。
        self._lock = threading.RLock()
        self._initialization_error: str | None = None
        self._last_call = "not_run"
        self._last_error: str | None = None
        self._load_char_confusion()

    def _load_char_confusion(self):
        fix_dir = self.assets_dir / "ocr_fix"
        if not fix_dir.is_dir():
            return
        fix_map: dict[str, set[str]] = {}
        for json_file in fix_dir.glob("*.json"):
            data = read_json_file(str(json_file), default={})
            if isinstance(data, dict):
                for orig, confused in data.items():
                    if isinstance(confused, list):
                        fix_map.setdefault(orig, set()).update(confused)
                    elif isinstance(confused, str):
                        fix_map.setdefault(orig, set()).add(confused)
        self._char_confusion = {k: tuple(v) for k, v in fix_map.items()}

    @property
    def status(self) -> dict[str, str | bool | None]:
        """返回状态快照；查询不会触发模型载入或把失败当作正常无文字。

        initialization_error 保留载入失败原因，last_error 记录最近一次推理失败。
        初始化失败后需显式 retry_initialization，避免每帧重复载入。
        """
        with self._lock:
            initialization = ("ready" if self._ocr_model is not None else
                              "failed" if self._initialized else "not_initialized")
            return {
                "initialization": initialization,
                "available": self._ocr_model is not None,
                "initialization_error": self._initialization_error,
                "last_call": self._last_call,
                "last_error": self._last_error,
            }

    def initialize(self, retry: bool = False) -> bool:
        """只载入实装发行包内的本地模型；不下载、不切换备用依赖。"""
        with self._lock:
            if self._ocr_model is not None:
                return True
            if self._initialized and not retry:
                return False
            try:
                from onnxocr.onnx_paddleocr import ONNXPaddleOcr
                # 0.0.14 必须显式给 use_openvino；项目已声明此后端依赖。
                options = {}
                if self.model_dir is not None:
                    paths = {'det_model_dir': self.model_dir/'det/det.onnx',
                             'rec_model_dir': self.model_dir/'rec/rec.onnx',
                             'rec_char_dict_path': self.model_dir/'ppocrv5_dict.txt'}
                    for path in paths.values():
                        if not path.is_file() or path.stat().st_size == 0:
                            raise FileNotFoundError(f'缺少本地OCR文件：{path}')
                    options = {key: str(path) for key, path in paths.items()}
                _ov = None
                _orig_compile = None
                try:
                    import openvino as _ov
                    _orig_compile = _ov.Core.compile_model
                    def _limited_compile(core_self, model, device_name=None, config=None, *a, **kw):
                        cfg = dict(config) if isinstance(config, dict) else {}
                        if device_name is None or 'CPU' in str(device_name).upper():
                            cfg.setdefault('INFERENCE_NUM_THREADS', 2)
                            cfg.setdefault('NUM_STREAMS', '1')
                        if device_name is not None:
                            return _orig_compile(core_self, model, device_name, cfg, *a, **kw)
                        return _orig_compile(core_self, model, config=cfg, *a, **kw)
                    _ov.Core.compile_model = _limited_compile
                except Exception:
                    _ov = None
                try:
                    self._ocr_model = ONNXPaddleOcr(
                        **options, use_angle_cls=False, use_openvino=True, use_npu=False,
                        save_crop_res=False, drop_score=0.0, logger=logger,
                    )
                finally:
                    if _ov is not None and _orig_compile is not None:
                        _ov.Core.compile_model = _orig_compile
            except Exception as exc:
                self._ocr_model = None
                self._initialization_error = f"{type(exc).__name__}: {exc}"
                logger.warning("OCR 推理引擎未就绪: %s", self._initialization_error)
            else:
                self._initialization_error = None
                self._last_call = "not_run"
                self._last_error = None
                logger.info("ONNXPaddleOcr 本地模型初始化成功")
            self._initialized = True
            return self._ocr_model is not None

    def retry_initialization(self) -> bool:
        """失败后重试；已经可用的模型不会重复载入。"""
        return self.initialize(retry=True)

    def _get_model(self):
        with self._lock:
            self.initialize()
            return self._ocr_model

    def _record_call(self, outcome: str, error: str | None = None):
        with self._lock:
            self._last_call = outcome
            self._last_error = error

    @staticmethod
    def _parse_result(results, offset_x: int, offset_y: int, threshold: float) -> list[Box]:
        """解析实装 ONNXPaddleOcr.ocr 的单帧嵌套结果 [[quad, (text, score)]]."""
        if results is None:
            return []
        if not isinstance(results, (list, tuple)):
            raise ValueError("OCR 结果必须为单帧外层列表")
        if len(results) == 0:
            return []
        if len(results) != 1:
            raise ValueError("OCR 单帧结果必须只有一个外层元素")
        items = results[0]
        if items is None:
            return []
        if not isinstance(items, (list, tuple)):
            raise ValueError("OCR 帧结果必须为文字项列表")
        boxes = []
        for item in items:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("OCR 文字项必须包含多边形与文本置信度")
            poly, text_info = item
            if not isinstance(text_info, (list, tuple)) or len(text_info) != 2:
                raise ValueError("OCR 文本结果必须为 (text, score)")
            text, score = text_info[0], float(text_info[1])
            points = np.asarray(poly, dtype=float)
            if (points.shape != (4, 2) or not np.isfinite(points).all()
                    or not np.isfinite(score)):
                raise ValueError("OCR 多边形或置信度无效")
            if score < threshold:
                continue
            x_min, y_min = points.min(axis=0)
            x_max, y_max = points.max(axis=0)
            boxes.append(Box(
                x=offset_x + int(x_min), y=offset_y + int(y_min),
                width=int(x_max - x_min), height=int(y_max - y_min),
                confidence=score, name=str(text).strip(),
            ))
        return boxes

    def _compile_fuzzy_pattern(self, pattern_str: str) -> re.Pattern:
        """根据字符混淆表构建模糊正则。"""
        if not self._char_confusion:
            return re.compile(re.escape(pattern_str))

        parts = []
        for ch in pattern_str:
            if ch in self._char_confusion:
                confused = "".join(re.escape(c) for c in self._char_confusion[ch])
                parts.append(f"[{re.escape(ch)}{confused}]")
            else:
                parts.append(re.escape(ch))
        return re.compile("".join(parts))

    def ocr(
        self,
        frame: np.ndarray,
        box: Box | tuple[int, int, int, int] | None = None,
        match: str | re.Pattern | None = None,
        threshold: float = 0.0,
    ) -> list[Box]:
        """对给定图像帧或区域执行文字识别。

        Returns:
            list[Box]: 识别出的文字区域框列表，name 字段为识别到的文字内容。
        """
        if frame is None or frame.size == 0:
            self._record_call("empty_input")
            return []

        offset_x, offset_y = 0, 0
        target_img = frame

        if box is not None:
            h, w = frame.shape[:2]
            if isinstance(box, Box):
                bx, by, bw, bh = box.x, box.y, box.width, box.height
            else:
                bx, by, bw, bh = box
            bx = max(0, min(w, bx))
            by = max(0, min(h, by))
            bw = max(0, min(w - bx, bw))
            bh = max(0, min(h - by, bh))
            if bw <= 0 or bh <= 0:
                self._record_call("empty_input")
                return []
            target_img = frame[by:by + bh, bx:bx + bw]
            offset_x, offset_y = bx, by

        with self._lock:
            model = self._get_model()
            if model is None:
                self._record_call("unavailable", self._initialization_error)
                return []
            try:
                # .ocr 返回单帧嵌套结果；__call__ 是内部检测/识别元组协议。
                results = model.ocr(target_img)
                boxes = sort_boxes(self._parse_result(results, offset_x, offset_y, threshold))
                if match is not None:
                    pattern = (self._compile_fuzzy_pattern(match)
                               if isinstance(match, str) else match)
                    boxes = [b for b in boxes if pattern.search(b.name)]
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                self._record_call("error", error)
                logger.warning("OCR 处理异常: %s", error)
                return []
            self._record_call("ok" if boxes else "empty")
            return boxes

    def try_ocr_with_status(self, image):
        """后台使用已预热的模型；与框一起取本次状态，不在调用方再读共享状态。"""
        if not self._lock.acquire(blocking=False):
            return (), 'busy'
        try:
            if self._ocr_model is None:
                return (), 'unavailable'
            return self.ocr(image), self._last_call
        finally:
            self._lock.release()


_OCR: OCREngine | None = None
_OCR_LOCK = threading.Lock()


def get_ocr_engine() -> OCREngine:
    global _OCR
    with _OCR_LOCK:
        if _OCR is None:
            _OCR = OCREngine()
        return _OCR
