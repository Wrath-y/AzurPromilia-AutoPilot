"""自研任务执行引擎与基础任务基类（纯原生 BaseTask 与 TaskRunner）。"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable, Generator

import cv2
import numpy as np

from src.core.capture import FrameRegistry, ScreenCapture, get_screen_capture
from src.core.config import Config
from src.core.exceptions import TaskDisabledException, WaitFailedException
from src.core.geometry import Box
from src.core.interaction import NativeInteraction
from src.core.logger import Logger
from src.core.ocr import OCREngine, get_ocr_engine
from src.core.template_matcher import TemplateMatcher, get_template_matcher

logger = Logger.get_logger(__name__)


class BaseTask:
    """所有游戏自动化任务的纯原生基类。"""

    config_key_migrations: dict[str, str] = {}
    config_value_migrations: dict[str, Any] = {}

    def __init__(self, executor: Any = None, app: Any = None, *,
                 capture=None, interaction=None, template_matcher=None,
                 ocr_engine=None, metadata_only: bool = False, data_root: str | Path | None = None):
        self._config_root = Path(data_root).resolve() if data_root is not None else None
        self.name = self.__class__.__name__
        self.description = ""
        self.enabled = False
        self.paused = False
        self._pause_started_at: float | None = None
        self._paused_total: float = 0.0

        self.exit_event = threading.Event()
        self.executor = executor or self
        self.app = app

        self.logger = Logger.get_logger(self.name)
        self.info: dict[str, Any] = {}
        self.default_config: dict[str, Any] = {}
        self.config_description: dict[str, str] = {}
        self.config_type: dict[str, Any] = {}
        self.config: Config = Config(self._config_path(), auto_save=True)

        # Metadata construction must not create OS input/capture channels.
        self.metadata_only = metadata_only
        self._capture = capture
        self._interaction = interaction
        self._template_matcher = template_matcher
        self._ocr_engine = ocr_engine
        self._dependency_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._frames = FrameRegistry()
        self._frame_lock = threading.Lock()

        self.frame: np.ndarray | None = None
        self.frame_timestamp: float = 0.0
        self.frame_sequence: int = 0

        # 框架超时与稳定时间默认值
        self.wait_scene_timeout: float = 30.0
        self.wait_until_settle_time: float = 0.0
        self.pause_start: float | None = None

    def _dependency(self, name, factory):
        with self._dependency_lock:
            value = getattr(self, name)
            if value is None:
                if self.metadata_only:
                    raise RuntimeError("离线元数据任务没有运行时通道")
                value = factory()
                setattr(self, name, value)
            return value

    def _create_capture(self):
        return get_screen_capture()

    def prepare_capture(self):
        """新一轮启动前的截图准备钩子；在执行器生命周期锁内调用。"""

    @property
    def capture(self):
        return self._dependency("_capture", self._create_capture)

    @capture.setter
    def capture(self, value):
        self._capture = value

    @property
    def interaction(self):
        return self._dependency("_interaction", NativeInteraction)

    @interaction.setter
    def interaction(self, value):
        self._interaction = value

    @property
    def template_matcher(self):
        return self._dependency("_template_matcher", get_template_matcher)

    @template_matcher.setter
    def template_matcher(self, value):
        self._template_matcher = value

    @property
    def ocr_engine(self):
        return self._dependency("_ocr_engine", get_ocr_engine)

    @ocr_engine.setter
    def ocr_engine(self, value):
        self._ocr_engine = value

    @property
    def method(self):
        """Legacy capture-method entry point, backed by exact frame identity."""
        return self

    def metadata_for_frame(self, frame):
        return self._frames.metadata_for_frame(frame)

    def timestamp_for_frame(self, frame):
        return self._frames.timestamp_for_frame(frame)

    def _check_exit(self):
        if self.exit_event.is_set() or (self.executor is not self and
                getattr(self.executor, "exit_event", self.exit_event).is_set()):
            raise TaskDisabledException()

    def _wait_if_paused(self):
        self._check_exit()
        while self.paused:
            self.exit_event.wait(0.02)
            self._check_exit()

    def tr(self, message: str) -> str:
        """多语言国际化占位（当前直通原串）。"""
        return message

    def after_init(self, executor: Any = None, scene: Any = None):
        """兼容初始化生命周期。"""
        if executor is not None:
            self.executor = executor
        self.load_config()

    def _config_path(self):
        if self._config_root is not None:
            return str(self._config_root / 'configs' / f'{self.__class__.__name__}.json')
        return self.__class__.__name__

    def load_config(self):
        """载入配置并应用键值迁移。"""
        task_name = self.__class__.__name__
        from src.core.config_migration import migrate_config_file_keys
        if self.config_key_migrations and not self.metadata_only:
            if self._config_root is None:
                migrate_config_file_keys(task_name, self.config_key_migrations)
            else:
                migrate_config_file_keys(task_name, self.config_key_migrations, directory=self._config_root / 'configs')

        cfg = Config(self._config_path(), default_data=self.default_config, auto_save=not self.metadata_only)
        if self.metadata_only and not cfg.load_error:
            # 只在内存补旧键，默认值不能掩盖文件里实际保存的旧配置；不改写只读文件。
            for old, new in self.config_key_migrations.items():
                if old in cfg.loaded_keys and new not in cfg.loaded_keys:
                    cfg[new] = cfg[old]
        # 执行值迁移
        for key, mig_fn in self.config_value_migrations.items():
            if callable(mig_fn) and not cfg.load_error:
                res = mig_fn(cfg, key)
                from src.core.config_migration import _NO_MIGRATION
                if res is not _NO_MIGRATION:
                    cfg[key] = res
        cfg.auto_save = True
        self.config = cfg

    # ── 状态与日志 ────────────────────────────────────────────

    def info_set(self, key: str, value: Any):
        """更新发布给 UI 的状态字典项。"""
        self.info[key] = value

    def log_info(self, msg: str, *args, **kwargs):
        notify = kwargs.pop("notify", False)
        self.logger.info(msg, *args, **kwargs)
        if notify:
            self.notification("Info", str(msg))

    def log_error(self, msg: str, *args, **kwargs):
        notify = kwargs.pop("notify", False)
        self.logger.error(msg, *args, **kwargs)
        if notify:
            self.notification("Error", str(msg))

    def log_warning(self, msg: str, *args, **kwargs):
        notify = kwargs.pop("notify", False)
        self.logger.warning(msg, *args, **kwargs)
        if notify:
            self.notification("Warning", str(msg))

    def log_debug(self, msg: str, *args, **kwargs):
        kwargs.pop("notify", False)
        self.logger.debug(msg, *args, **kwargs)

    def notification(self, title: str, message: str):
        self.log_info(f"Notification: [{title}] {message}")

    def reset_scene(self):
        pass

    # ── 分辨率与键盘（供基座层与控制器使用）────────────────────

    @property
    def width(self) -> int:
        """当前画面宽度（无帧时取 1920 基准）。"""
        frame = self.frame
        return int(frame.shape[1]) if frame is not None and frame.ndim >= 2 else 1920

    @property
    def height(self) -> int:
        """当前画面高度（无帧时取 1080 基准）。"""
        frame = self.frame
        return int(frame.shape[0]) if frame is not None and frame.ndim >= 2 else 1080

    def send_key_down(self, key: Any, activate: bool = True) -> bool:
        """按下按键（走输入层；``activate`` 为 False 时要求调用方已确认前台）。"""
        self._wait_if_paused()
        return self.interaction.send_key_down(key, activate=activate)

    def send_key_up(self, key: Any) -> bool:
        """松开按键（配对保护在输入层内部处理）。"""
        return self.interaction.send_key_up(key)

    def send_key(self, key: Any, down_time: float = 0.02, after_sleep: float = 0,
                 interval: int = -1) -> bool:
        """单击一次按键。

        Args:
            key: 键名。
            down_time: 按下时长。
            after_sleep: 释放后的等待。
            interval: 兼容参数（历史接口保留，当前不额外使用）。

        Returns:
            bool: 是否发送成功。
        """
        pressed = self.send_key_down(key)
        if not pressed:
            return False
        try:
            if down_time > 0:
                self.sleep(down_time)
        finally:
            released = self.send_key_up(key)
        if after_sleep > 0:
            self.sleep(after_sleep)
        return released

    # ── 帧捕获与活动计时 ──────────────────────────────────────

    def next_frame(self) -> np.ndarray | None:
        """获取最新一帧游戏画面。"""
        self._wait_if_paused()
        with self._frame_lock:
            self._check_exit()
            capture = self.capture
            frame, ts = capture.capture_frame()
            self._check_exit()  # a blocked capture may complete after stop
            status = getattr(capture, "status", None)
            if callable(status):
                details = status()
                self.info.update({"截图后端": details.get("active", "未知"),
                                  "截图等待(ms)": details.get("read_ms"),
                                  "截图帧龄(ms)": details.get("frame_age_ms"),
                                  "截图回退原因": details.get("last_error") or "无"})
            metadata = self._frames.record(frame, ts)
            self.frame = frame if metadata is not None else None
            self.frame_timestamp = metadata.timestamp if metadata is not None else 0.0
            self.frame_sequence = metadata.sequence if metadata is not None else 0
            return self.frame

    def active_time(self) -> float:
        """单调活动时钟（扣除暂停期间的时长）。"""
        with self._state_lock:
            now = time.monotonic()
            cur_pause = (now - self._pause_started_at) if self._pause_started_at is not None else 0.0
            return now - self._paused_total - cur_pause

    def sleep(self, seconds: float):
        """暂停感知的安全睡眠。"""
        self._check_exit()
        if seconds <= 0:
            return True
        deadline = self.active_time() + seconds
        while True:
            self._wait_if_paused()
            remaining = deadline - self.active_time()
            if remaining <= 0:
                return True
            self.exit_event.wait(min(remaining, 0.05))

    def loop(
        self,
        timeout: float = 0,
        yield_frame: bool = True,
        raise_if_time_out: bool = False,
    ) -> Generator[np.ndarray | None, None, None]:
        """按帧推进的循环发生器。"""
        start = self.active_time()
        while not self.exit_event.is_set() and self.enabled:
            self._wait_if_paused()
            if timeout > 0 and (self.active_time() - start) > timeout:
                if raise_if_time_out:
                    raise WaitFailedException(f"循环超时（{timeout} 秒）")
                break
            if yield_frame:
                frame = self.next_frame()
                yield frame
            else:
                yield None
            time.sleep(0.01)

    def wait_until(
        self,
        condition: Callable[[], Any],
        time_out: float = 0,
        pre_action: Callable[[], None] | None = None,
        post_action: Callable[[], None] | None = None,
        settle_time: float = -1,
        raise_if_not_found: bool = False,
    ) -> Any:
        """等待 condition 成立（支持暂停期间冻结超时）。"""
        self._check_exit()
        start = self.active_time()
        if time_out <= 0:
            time_out = self.wait_scene_timeout
        settled_start = None

        while not self.exit_event.is_set() and self.enabled:
            self._wait_if_paused()
            if self.active_time() - start > time_out:
                break
            if pre_action is not None:
                pre_action()
            self.next_frame()
            res = condition()
            if res:
                if settle_time <= 0:
                    return res
                now = self.active_time()
                if settled_start is None:
                    settled_start = now
                elif now - settled_start >= settle_time:
                    return res
                continue

            settled_start = None
            if post_action is not None:
                post_action()
            if (self.active_time() - start) > time_out:
                break
            time.sleep(0.02)

        self._check_exit()
        if raise_if_not_found:
            raise WaitFailedException("等待条件超时")
        return None

    # ── 视觉识别快捷方法 ──────────────────────────────────────

    def find_feature(self, feature_name, threshold=0, box=None, frame=None,
                     horizontal_variance=0, vertical_variance=0,
                     use_gray_scale=False, x=-1, y=-1, to_x=-1, to_y=-1,
                     width=-1, height=-1, canny_lower=0, canny_higher=0,
                     frame_processor=None, template=None, mask_function=None,
                     match_method=cv2.TM_CCOEFF_NORMED, screenshot=False,
                     limit=0, target_height=0):
        if frame is None:
            frame = self.frame
        if frame is None or frame.size == 0:
            return []
        if box is None and any(v >= 0 for v in (x, y, to_x, to_y, width, height)):
            box = self._region_for_frame(frame, max(0, x), max(0, y),
                                         to_x if to_x >= 0 else 1,
                                         to_y if to_y >= 0 else 1,
                                         max(0, width), max(0, height))
        return self._match_features(frame, feature_name, threshold, box,
                                    horizontal_variance, vertical_variance,
                                    use_gray_scale, limit, match_method, template,
                                    frame_processor, mask_function,
                                    canny_lower, canny_higher, target_height)

    def find_one(self, feature_name, threshold=0, box=None, frame=None,
                 horizontal_variance=0, vertical_variance=0,
                 use_gray_scale=False, canny_lower=0, canny_higher=0,
                 frame_processor=None, template=None, mask_function=None,
                 match_method=cv2.TM_CCOEFF_NORMED, screenshot=False,
                 limit=1, target_height=0):
        if frame is None:
            frame = self.frame
        if frame is None or frame.size == 0:
            return None
        # Default path delegates exactly once (no dynamic re-entry to mixin).
        if (not isinstance(feature_name, (list, tuple)) and template is None
                and frame_processor is None and mask_function is None
                and not canny_lower and not canny_higher and not target_height
                and match_method == cv2.TM_CCOEFF_NORMED):
            return self.template_matcher.find_one(
                frame=frame, feature_name=feature_name, threshold=threshold,
                box=box, horizontal_variance=horizontal_variance,
                vertical_variance=vertical_variance, use_gray_scale=use_gray_scale)
        matches = self._match_features(frame, feature_name, threshold, box,
                                       horizontal_variance, vertical_variance,
                                       use_gray_scale, 1, match_method, template,
                                       frame_processor, mask_function,
                                       canny_lower, canny_higher, target_height)
        return matches[0] if matches else None

    def _match_features(self, frame, names, threshold, box, hv, vv, gray,
                        limit, method, template, processor, mask, lower, upper, target_height):
        names = names if isinstance(names, (list, tuple)) else [names]
        matcher = self.template_matcher
        scale = target_height / frame.shape[0] if target_height > 0 else 1.0
        transformed = template is not None or processor is not None or mask is not None or lower or upper or scale != 1

        def process(image):
            image = image.copy()
            if scale != 1:
                image = cv2.resize(image, (max(1, round(image.shape[1] * scale)),
                                           max(1, round(image.shape[0] * scale))))
            for transform in (processor, mask):
                if transform is not None:
                    original_shape = image.shape[:2]
                    image = transform(image)
                    if not isinstance(image, np.ndarray) or image.shape[:2] != original_shape:
                        raise ValueError("模板预处理必须保持图像尺寸")
            if lower or upper:
                image = cv2.Canny(image, lower, upper)
            return image

        image = process(frame) if transformed else frame
        region = box
        if box is not None and scale != 1:
            region = (box.scale(scale) if isinstance(box, Box)
                      else tuple(round(value * scale) for value in box))
        matches = []
        for name in names:
            selected = matcher
            if transformed:
                tpl, position = matcher.get_template(name) if template is None else (template, None)
                if tpl is None or tpl.size == 0:
                    continue
                processed_template = process(tpl)
                if position is not None and scale != 1:
                    position = tuple(round(value * scale) for value in position)
                # Local template view, never mutate shared singleton/cache.
                class PreparedMatcher(TemplateMatcher):
                    def __init__(self, prepared, coordinates):
                        self.prepared, self.coordinates = prepared, coordinates
                    def get_template(self, _name):
                        return self.prepared, self.coordinates
                selected = PreparedMatcher(processed_template, position)
            matches.extend(selected.find_feature(
                frame=image, feature_name=name, threshold=threshold, box=region,
                horizontal_variance=hv, vertical_variance=vv,
                use_gray_scale=gray, limit=limit, match_method=method))
        matches.sort(key=lambda item: item.confidence, reverse=True)
        if limit > 0:
            matches = matches[:limit]
        return [item.scale(1 / scale) for item in matches] if scale != 1 else matches

    @staticmethod
    def _region_for_frame(frame, x, y, to_x, to_y, width, height, name=None):
        fh, fw = frame.shape[:2]
        px, py = round(x * fw if x <= 1 else x), round(y * fh if y <= 1 else y)
        pw = round(width * fw if width <= 1 else width) if width > 0 else round((to_x * fw if to_x <= 1 else to_x) - px)
        ph = round(height * fh if height <= 1 else height) if height > 0 else round((to_y * fh if to_y <= 1 else to_y) - py)
        return Box(px, py, max(0, pw), max(0, ph), name=name or "")

    def ocr(self, frame=None, box=None, match=None, threshold=0.0, *,
            x=0, y=0, to_x=1, to_y=1, width=0, height=0,
            name=None, target_height=0, lib="default", log=False, screenshot=False):
        if frame is None:
            frame = self.frame
        if frame is None:
            frame = self.next_frame()
        if frame is None or frame.size == 0:
            return []
        if box is None:
            box = self._region_for_frame(frame, x, y, to_x, to_y, width, height, name)
        if target_height <= 0:
            return self.ocr_engine.ocr(frame, box=box, match=match, threshold=threshold)
        bx, by, bw, bh = (box.x, box.y, box.width, box.height) if isinstance(box, Box) else box
        fh, fw = frame.shape[:2]
        bx, by = max(0, min(fw, int(bx))), max(0, min(fh, int(by)))
        bw, bh = max(0, min(fw - bx, int(bw))), max(0, min(fh - by, int(bh)))
        if not bw or not bh:
            return []
        scaled_width = max(1, round(bw * target_height / bh))
        image = cv2.resize(frame[by:by + bh, bx:bx + bw], (scaled_width, int(target_height)))
        results = self.ocr_engine.ocr(image, box=None, match=match, threshold=threshold)
        sx, sy = bw / scaled_width, bh / int(target_height)
        return [Box(bx + round(item.x * sx), by + round(item.y * sy),
                    round(item.width * sx), round(item.height * sy),
                    confidence=item.confidence, name=item.name) for item in results]

    def wait_ocr(self, x: float = 0, y: float = 0, to_x: float = 1, to_y: float = 1,
                 width: float = 0, height: float = 0, box: Any = None,
                 name: str | None = None, match: Any = None, threshold: float = 0.0,
                 frame: np.ndarray | None = None, target_height: int = 0,
                 time_out: float = 0, raise_if_not_found: bool = False,
                 post_action: Any = None, log: bool = False, screenshot: bool = False,
                 settle_time: float = -1, lib: str = "default"):
        """等待 OCR 目标出现并返回首个命中 Box。

        Args:
            x / y / to_x / to_y: 相对区域（未给 ``box`` 时按比例换算）。
            width / height: 显式区域尺寸；为 0 时用 to_x/to_y 推算。
            box: 直接指定识别区域（优先于比例参数）。
            match: 文本 / 正则 / 列表，交由 OCR 引擎过滤。
            frame: 输入帧；缺省取当前帧。
            time_out: 等待上限（秒）；0 表示沿用框架默认。
            raise_if_not_found: 超时是否抛 ``WaitFailedException``。

        Returns:
            Box | None: 命中返回首个结果，超时返回 None。
        """
        def probe():
            result = self.ocr(frame=frame, box=box, match=match, threshold=threshold,
                              x=x, y=y, to_x=to_x, to_y=to_y,
                              width=width, height=height, name=name,
                              target_height=target_height, lib=lib)
            if not result:
                if post_action is not None:
                    post_action()
                return None
            if log:
                self.log_info(f"wait_ocr 命中: {result[0]}")
            return result[0]

        return self.wait_until(probe, time_out=time_out, settle_time=settle_time,
                               raise_if_not_found=raise_if_not_found)

    def draw_boxes(self, tag: str, boxes: Any, color: str = "green", debug: bool = False):
        """绘制调试框（自研引擎无覆盖层：仅在调试模式下记日志）。

        保留该接口是为了兼容基座层的 Action 编排调用；实际可视化由
        界面侧负责，引擎层不做屏幕覆盖。
        """
        if not (debug or getattr(self.config, "get", lambda *a, **k: None)("debug", False)):
            return
        try:
            count = len(boxes) if boxes is not None else 0
        except TypeError:
            count = 1
        self.log_debug(f"draw_boxes[{tag}] {count} 个 ({color})")

    # ── 坐标换算与输入 ────────────────────────────────────────

    def box_of_screen(
        self,
        x: float = 0,
        y: float = 0,
        to_x: float = 1.0,
        to_y: float = 1.0,
        width: float = 0.0,
        height: float = 0.0,
        name: str | None = None,
        hcenter: bool = False,
        vcenter: bool = False,
        confidence: float = 1.0,
    ) -> Box:
        fw = 1920
        fh = 1080
        if self.frame is not None and self.frame.size > 0:
            fh, fw = self.frame.shape[:2]

        px = int(round(x * fw if x <= 1.0 else x))
        py = int(round(y * fh if y <= 1.0 else y))
        if width > 0:
            pw = int(round(width * fw if width <= 1.0 else width))
        else:
            pw = int(round((to_x * fw if to_x <= 1.0 else to_x) - px))
        if height > 0:
            ph = int(round(height * fh if height <= 1.0 else height))
        else:
            ph = int(round((to_y * fh if to_y <= 1.0 else to_y) - py))

        return Box(x=px, y=py, width=max(0, pw), height=max(0, ph), confidence=confidence, name=name or "")

    def box_of_screen_scaled(self, original_w: int, original_h: int, x: float, y: float, **kwargs) -> Box:
        fw = 1920
        fh = 1080
        if self.frame is not None and self.frame.size > 0:
            fh, fw = self.frame.shape[:2]
        sx = fw / float(original_w) if original_w else 1.0
        sy = fh / float(original_h) if original_h else 1.0
        return self.box_of_screen(x * sx, y * sy, **kwargs)

    def click(self, x: Any = -1, y: int = -1, *args, **kwargs) -> bool:
        if isinstance(x, Box):
            cx, cy = x.center
            return self.interaction.click(cx, cy)
        if isinstance(x, (tuple, list)) and len(x) >= 2:
            return self.interaction.click(int(x[0]), int(x[1]))
        if x >= 0 and y >= 0:
            return self.interaction.click(int(x), int(y))
        return False

    def click_box(self, box: Box | None = None, *args, **kwargs) -> bool:
        if box is not None:
            return self.click(box)
        return False

    def click_relative(self, rx: float, ry: float, *args, **kwargs) -> bool:
        fw = 1920
        fh = 1080
        if self.frame is not None and self.frame.size > 0:
            fh, fw = self.frame.shape[:2]
        px = int(round(rx * fw if rx <= 1.0 else rx))
        py = int(round(ry * fh if ry <= 1.0 else ry))
        return self.interaction.click(px, py)

    def middle_click_relative(self, rx: float, ry: float, *args, **kwargs) -> bool:
        fw = 1920
        fh = 1080
        if self.frame is not None and self.frame.size > 0:
            fh, fw = self.frame.shape[:2]
        px = int(round(rx * fw if rx <= 1.0 else rx))
        py = int(round(ry * fh if ry <= 1.0 else ry))
        # 发送中键消息
        return self.interaction.mouse_down(px, py, button="middle") and self.interaction.mouse_up(px, py, button="middle")

    def back(self) -> bool:
        """发送 Esc 返回键。"""
        return self.interaction.key_press("escape")

    def screenshot(self, prefix: str = "shot") -> str | None:
        """截取当前屏幕并保存。"""
        frame = self.next_frame()
        if frame is None or frame.size == 0:
            return None
        folder = Path("screenshots")
        folder.mkdir(parents=True, exist_ok=True)
        ts_str = time.strftime("%Y%m%d_%H%M%S")
        path = folder / f"{prefix}_{ts_str}.png"
        from src.image.detection_assets import write_image
        if not write_image(path, frame):
            return None
        return str(path)

    # ── 任务生命周期 ──────────────────────────────────────────

    def pause(self):
        with self._state_lock:
            if not self.paused:
                self.paused = True
                self._pause_started_at = time.monotonic()
                self.pause_start = self._pause_started_at
                self.log_info("任务已暂停")

    def unpause(self):
        with self._state_lock:
            if self.paused:
                self.paused = False
                if self._pause_started_at is not None:
                    self._paused_total += max(0.0, time.monotonic() - self._pause_started_at)
                    self._pause_started_at = None
                self.pause_start = None
                self.log_info("任务已恢复")

    def disable(self):
        self.enabled = False
        self.exit_event.set()
        self.log_info("任务已停止/禁用")

    def is_task_disabled(self) -> bool:
        return not self.enabled or self.exit_event.is_set()

    def run(self):
        """具体任务子类实现主逻辑。"""
        raise NotImplementedError


class TriggerTask(BaseTask):
    """触发型任务基类。"""
    pass


class TaskRunner:
    """管理任务的后台执行线程与生命周期。

    运行期任务的 ``executor`` 指向本对象，因此这里必须暴露任务侧被
    控制器调用的能力（输入层、截图器等）——目前统一委托给被管理的任务实例，
    避免出现 ``task.executor.interaction`` 这类取不到属性的断链。
    """

    def __init__(self, task: BaseTask):
        self.task = task
        self.thread: threading.Thread | None = None
        self.current_task: BaseTask | None = None
        self.exit_event = threading.Event()
        self.paused = False
        self.pause_start: float | None = None
        self.wait_scene_timeout: float = 30.0
        self.wait_until_settle_time: float = 0.0
        self._lock = threading.RLock()
        self._stopping = False
        self.cleanup_error: str | None = None
        self._capture_cleanup_pending = False

    @property
    def method(self):
        return self.task

    @property
    def stopping(self):
        return self._stopping and self.thread is not None and self.thread.is_alive()

    # ── 委托给任务实例的能力（控制器经 executor 访问）──────────

    @property
    def interaction(self):
        """输入层（键鼠通道）。"""
        return self.task.interaction

    @property
    def capture(self):
        """截图器。"""
        return self.task.capture

    def reset_scene(self):
        self.task.reset_scene()

    def _release_inputs(self) -> bool:
        interaction = self.task._interaction
        release = getattr(interaction, "release_all", None)
        if callable(release):
            try:
                if release() is False:
                    self.cleanup_error = "owned input release unconfirmed"
                    self.task.log_error(self.cleanup_error)
                    return False
            except Exception as exc:
                self.cleanup_error = f"input cleanup failed: {exc}"
                self.task.log_error(self.cleanup_error)
                return False
        self.cleanup_error = None
        return True

    def _close_capture(self) -> bool:
        # 只处理已初始化的捕获器；元数据/Mock不得因此打开真实通道。
        close = getattr(self.task._capture, "close", None)
        if callable(close):
            try:
                if close() is False:
                    self.cleanup_error = "截图资源关闭尚未确认"
                    self._capture_cleanup_pending = True
                    return False
            except Exception as exc:
                self.cleanup_error = f"截图资源清理失败：{exc}"
                self._capture_cleanup_pending = True
                self.task.log_error(self.cleanup_error)
                return False
        self._capture_cleanup_pending = False
        return True

    def start(self) -> bool:
        with self._lock:
            if self.task.metadata_only:
                return False
            if self.thread and self.thread.is_alive():
                if not self._stopping and self.task.paused:
                    self.resume()
                    return True
                return False
            if not self._release_inputs() or (self._capture_cleanup_pending and not self._close_capture()):
                return False
            try:
                self.task.prepare_capture()
            except Exception as exc:
                self.cleanup_error = f"截图准备失败：{exc}"
                self.task.log_error(self.cleanup_error)
                return False
            self._stopping = False
            self.exit_event.clear()
            self.task.exit_event.clear()
            self.task.unpause()
            self.paused = False
            self.pause_start = None
            self.task.enabled = True
            self.current_task = self.task
            self.task.executor = self

            def _worker():
                try:
                    self.task.run()
                except TaskDisabledException:
                    pass
                except Exception as e:
                    self.task.log_error(f"任务执行异常: {e}")
                finally:
                    self._release_inputs()
                    self._close_capture()
                    with self._lock:
                        self.task.enabled = False
                        self.task.unpause()
                        self.paused = False
                        self.pause_start = None
                        self.current_task = None

            self.thread = threading.Thread(target=_worker, name=f"task-{self.task.name}", daemon=True)
            self.thread.start()
            return True

    def pause(self):
        with self._lock:
            if self._stopping or not self.task.enabled:
                return False
            self.task.pause()
            self.paused = self.task.paused
            self.pause_start = self.task.pause_start
            self._release_inputs()
            return True

    def resume(self):
        with self._lock:
            if self._stopping or not self.task.enabled:
                return False
            self.task.unpause()
            self.paused = False
            self.pause_start = None
            return True

    def stop(self, timeout: float = 1.0) -> bool:
        with self._lock:
            self._stopping = True
            self.exit_event.set()
            self.task.disable()
            self.task.unpause()
            self.paused = False
            self.pause_start = None
            thread = self.thread
        released = self._release_inputs()
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        with self._lock:
            if thread and thread.is_alive():
                return False
            if self.thread is not thread:
                return False  # 旧停止请求不能关闭另一轮刚建立的截图通道。
            self.thread = None
            self.current_task = None
            self._stopping = False
            return self._close_capture() and released
