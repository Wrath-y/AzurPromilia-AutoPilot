"""可选浮标OCR独立实例；不与导航screen判定共用可变模型或锁。"""
from pathlib import Path
import threading

_SHARED_LOCK = threading.Lock()
_SHARED_ENGINES = {}


class IndependentRangeOCR:
    def __init__(self, *, model_dir, assets_dir):
        self.model_dir = Path(model_dir)
        self.assets_dir = Path(assets_dir)
        self.engine = None
        self.initialized = False

    def initialize(self):
        if not self.initialized:
            from src.core.ocr import OCREngine, get_ocr_engine
            self.initialized = True
            key = (str(self.assets_dir.resolve()), str(self.model_dir.resolve()))
            with _SHARED_LOCK:
                engine = _SHARED_ENGINES.get(key)
                if engine is None:
                    # 优先复用全局已初始化的本地 OCR 单例，避免每次进航线重复加载模型卡顿 ~1s。
                    global_engine = get_ocr_engine()
                    if (global_engine is not None and global_engine.status.get("available")
                            and (global_engine.model_dir is None
                                 or str(global_engine.model_dir.resolve()) == key[1])):
                        engine = global_engine
                    else:
                        engine = OCREngine(assets_dir=self.assets_dir, model_dir=self.model_dir)
                        if not engine.initialize():
                            engine = None
                    if engine is not None:
                        _SHARED_ENGINES[key] = engine
                self.engine = engine
        return self.engine is not None

    def __call__(self, *, frame, box, threshold=.85, log=False):
        if not self.initialize():
            return []
        try_fn = getattr(self.engine, 'try_ocr_with_status', None)
        if callable(try_fn):
            boxes, status = try_fn(frame, box=box, threshold=threshold)
            return boxes if status == 'ok' else []
        return self.engine.ocr(frame, box=box, threshold=threshold)
