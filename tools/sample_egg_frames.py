"""人工启动的奇波蛋帧采样：默认 Mock；--real 仅捕获指定游戏窗口。

不启动任务引擎，不导入键鼠通道，不聚焦窗口，不移动玩家。默认仅采样；
显式 --recognize 才在关闭捕获后运行非实时识别。用法见 sample_egg_frames.md。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time
from uuid import uuid4

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 1920, 1080
# 与现有小地图快照一致：中心 (144.5, 123)，半边长 110 像素。
MINIMAP_BOUNDS = (34, 13, 254, 233)
MAX_FRAMES = 24
MAX_SECONDS = 6.
MAX_FPS = 4.
MAX_DISK_MB = 256
MAX_MEMORY_MB = 128
DEFAULT_DISK_MB = 192
DEFAULT_MEMORY_MB = 96
MAX_INPUT_BYTES = 8 * 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024
TILE_WIDTH, TILE_HEIGHT, COLUMNS = 512, 224, 4
MIB = 1024 * 1024
MINIMAP_MODES = ('north_up', 'camera_up')
SAMPLE_SCENARIOS = ('stationary_turn', 'icon_dense_turn', 'moving_turn')


def sampling_metadata(source=None, *, minimap_mode=None, map_id=None, sample_scenario=None):
    """共享声明只写摘要；缺少模式保持未知，离线源的已知声明不能改写。"""
    if minimap_mode is not None and minimap_mode not in MINIMAP_MODES:
        raise ValueError('minimap_mode 必须为 north_up、camera_up 或 None（未知）')
    if sample_scenario is not None and sample_scenario not in SAMPLE_SCENARIOS:
        raise ValueError('sample_scenario 必须为 stationary_turn、icon_dense_turn 或 moving_turn')
    if map_id is not None and (not isinstance(map_id, str) or not map_id.strip()
            or len(map_id) > 128 or any(ord(char) < 32 for char in map_id)):
        raise ValueError('map_id 必须为 1–128 字符的非空地图标识，不能含控制字符')
    declared = {'minimap_mode': minimap_mode, 'map_id': map_id, 'sample_scenario': sample_scenario}
    if source is not None and source.mode == 'offline':
        for key, value in declared.items():
            original = source.metadata[key]
            if value is not None and value != original and (key == 'minimap_mode' or original is not None):
                raise ValueError(f'--offline 不能改写源 {key} 声明（原值 {original!r}，请求 {value!r}）')
            if original is not None:
                declared[key] = original
    declared['mode_basis'] = 'user_declared_unverified' if declared['minimap_mode'] is not None else None
    return declared


class SamplingError(RuntimeError):
    """采样边界不满足；保留已写证据并如实记录未完成。"""


@dataclass
class CaptureSample:
    image: object
    timestamp: float | None
    identity: dict | None
    sequence: int | None = None
    capture_time_unix: float | None = None
    capture_time_basis: str | None = None
    capture_clock: str = 'perf_counter'
    source_file: str | None = None
    capture_status: dict | None = None


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def bounded_plan(seconds=6., fps=4.):
    if not finite(seconds) or not 0 < seconds <= MAX_SECONDS:
        raise ValueError('采样时长须大于 0 且不超过 6 秒')
    if not finite(fps) or not 0 < fps <= MAX_FPS:
        raise ValueError('采样帧率须大于 0 且不超过 4fps')
    return min(MAX_FRAMES, math.ceil(seconds * fps))


class MockSource:
    """逐次生成一张合成帧，无窗口/输入模块、无预生成帧队列。"""
    mode = 'mock'

    def __init__(self, clock=time):
        self.clock = clock
        self.sequence = 0
        self.identity = {'kind': 'mock', 'window': 'synthetic-1920x1080'}

    def read(self):
        self.sequence += 1
        image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        image[:] = (24, 26, 30)
        cv2.circle(image, (144, 123), 85, (90, 100, 115), 2)
        cv2.ellipse(image, (185, 108), (7, 10), 0, 0, 360, (230, 235, 245), -1)
        cv2.circle(image, (185, 110), 4, (50, 185, 220), -1)
        cv2.putText(image, f'MOCK / synthetic frame {self.sequence}', (400, 400),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (210, 210, 210), 2)
        return CaptureSample(image, self.clock.perf_counter(), self.identity.copy(), self.sequence,
                             self.clock.time(), 'mock_generation', 'perf_counter')

    def close(self):
        return True


def game_window_candidates():
    """仅显式真实采样调用；只读枚举，不聚焦、不按前台或大小挑选。"""
    import psutil
    import win32gui
    import win32process
    owners = {p.info['pid'] for p in psutil.process_iter(['pid', 'name'])
              if (p.info.get('name') or '').casefold() == 'azurpromilia.exe'}
    windows = []
    def collect(hwnd, _context):
        if win32gui.IsWindowVisible(hwnd):
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            if pid in owners:
                if len(windows) >= 64:
                    raise SamplingError('游戏窗口数量异常，未启动采样')
                windows.append(dict(hwnd=hwnd, pid=pid, window_class=win32gui.GetClassName(hwnd),
                                    minimized=bool(win32gui.IsIconic(hwnd))))
        return True
    win32gui.EnumWindows(collect, None)
    return windows


def unique_game_hwnd(windows):
    if len(windows) != 1:
        raise SamplingError('须有且仅有一个可见AzurPromilia窗口；请打开游戏或关闭额外窗口后重试')
    window = windows[0]
    hwnd = window.get('hwnd')
    if (type(hwnd) is not int or hwnd <= 0 or window.get('window_class') != 'UnityWndClass'
            or window.get('minimized') is not False):
        raise SamplingError('唯一游戏窗口不是Unity窗口或已最小化，未启动采样')
    return hwnd


class RealSource:
    """显式 HWND 绑定，前后检查进程/窗口/客户区；禁止丢失后重新找窗口。"""
    mode = 'real'

    def __init__(self, hwnd, *, backend='wgc'):
        if backend not in ('wgc', 'gdi', 'bitblt'):
            raise ValueError('采样后端只能显式选择 wgc、gdi 或 bitblt')
        if type(hwnd) is not int or hwnd <= 0:
            raise ValueError('--real 必须提供已绑定游戏窗口的正整数 --hwnd')
        # 只有用户显式 --real 才导入捕获；不构造 Runtime、任务或输入通道。
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        import psutil
        import win32gui
        from src.core.capture import ScreenCapture
        from src.core.wgc_capture import client_geometry

        def window_state():
            if not win32gui.IsWindow(hwnd) or not win32gui.IsWindowVisible(hwnd):
                raise SamplingError('绑定窗口已关闭或不可见')
            geometry = client_geometry(hwnd)
            process = psutil.Process(geometry.process_id)
            name, window_class = process.name(), win32gui.GetClassName(hwnd)
            if name.casefold() != 'azurpromilia.exe' or window_class != 'UnityWndClass':
                raise SamplingError('绑定句柄不再属于已识别的游戏窗口')
            if (geometry.width, geometry.height) != (WIDTH, HEIGHT):
                raise SamplingError('游戏客户区必须固定为 1920×1080')
            if geometry.surface_width * geometry.surface_height > (WIDTH + 128) * (HEIGHT + 128):
                raise SamplingError('窗口捕获表面超过图像缓冲预算')
            return {'hwnd': hwnd, 'pid': geometry.process_id, 'process_created': process.create_time(),
                    'exe': name, 'window_class': window_class, 'geometry': asdict(geometry)}

        self._window_state = window_state
        self.identity = window_state()
        self._closed = False
        identity = self.identity

        class BoundScreenCapture(ScreenCapture):
            def ensure_hwnd(bound):
                if bound.hwnd != hwnd or window_state() != identity:
                    raise SamplingError('窗口身份或客户区发生变化，停止采样')
                return hwnd

        # 整轮显式选择，不在缺帧时混入另一个后端。
        self.backend = backend
        self.capture = BoundScreenCapture(hwnd=hwnd, backend=backend)
        self.clock_origin = time.perf_counter()
        self.wall_origin = time.time()

    def read(self):
        if self._window_state() != self.identity:
            raise SamplingError('窗口身份或客户区发生变化，停止采样')
        image, stamp = self.capture.capture_frame()
        if self._window_state() != self.identity:
            raise SamplingError('截图期间窗口身份或客户区发生变化，丢弃本帧')
        metadata = self.capture.metadata_for_frame(image) if image is not None else None
        if image is not None and (metadata is None or metadata.timestamp != stamp):
            raise SamplingError('截图缺少与图像身份匹配的源时间戳')
        basis = ('perf_counter_to_unix_estimate' if self.backend == 'wgc'
                 else 'gdi_acquisition_start_to_unix_estimate')
        return CaptureSample(image, stamp if image is not None else None, self.identity,
            metadata.sequence if metadata is not None else None,
            self.wall_origin + stamp - self.clock_origin if image is not None else None,
            basis if image is not None else None, capture_status=self.capture.status())

    def close(self):
        if self._closed:
            return True
        self._closed = self.capture.close()
        return self._closed


def safe_source_file(directory, relative):
    if not isinstance(relative, str) or not relative:
        raise SamplingError('离线帧缺少文件名')
    path = directory / relative
    if (Path(relative).is_absolute() or ':' in relative or not path.resolve().is_relative_to(directory.resolve())
            or any(p.is_symlink() or getattr(p, 'is_junction', lambda: False)()
                   for p in (path, *path.parents))):
        raise SamplingError('离线帧路径必须位于源目录内且不经过符号链接')
    return path


class OfflineSource:
    """按 summary.json 或 frames.json 的真实采集时间整理；不采用文件 mtime。"""
    mode = 'offline'

    def __init__(self, directory):
        self.directory = Path(directory).absolute()
        manifest = self.directory / 'summary.json'
        if not manifest.exists():
            manifest = self.directory / 'frames.json'
        manifest = safe_source_file(self.directory, manifest.name)
        with manifest.open('rb') as handle:
            raw = handle.read(MAX_MANIFEST_BYTES + 1)
        if len(raw) > MAX_MANIFEST_BYTES:
            raise SamplingError('离线清单超过 1MiB')
        data = json.loads(raw.decode('utf-8'))
        if not isinstance(data, dict):
            raise SamplingError('离线清单必须是对象')
        self.entries = data.get('frames')
        if not isinstance(self.entries, list) or not 1 <= len(self.entries) <= MAX_FRAMES:
            raise SamplingError('离线清单必须包含 1–24 条帧记录')
        planned = data.get('planned_frames', len(self.entries))
        if type(planned) is not int or not len(self.entries) <= planned <= MAX_FRAMES:
            raise SamplingError('离线计划帧数无效')
        self.planned_frames = planned
        self.metadata = sampling_metadata(
            minimap_mode=None if data.get('minimap_mode') == 'unknown' else data.get('minimap_mode'),
            map_id=data.get('map_id'), sample_scenario=data.get('sample_scenario'))
        self.identity = data.get('window_identity')
        self.capture_clock = data.get('capture_clock') or 'unknown'
        self.index = 0

    def read(self):
        entry = self.entries[self.index] if self.index < len(self.entries) else {}
        self.index += 1
        if not isinstance(entry, dict):
            raise SamplingError('离线帧条目必须是对象')
        relative = entry.get('full_frame', entry.get('file'))
        image = None
        if relative is not None:
            path = safe_source_file(self.directory, relative)
            try:
                with path.open('rb') as handle:
                    header = handle.read(24)
                    if (len(header) != 24 or header[:8] != b'\x89PNG\r\n\x1a\n'
                            or header[12:16] != b'IHDR'):
                        raise SamplingError('离线帧须为 PNG')
                    if struct.unpack('>II', header[16:24]) != (WIDTH, HEIGHT):
                        raise SamplingError('离线帧分辨率须固定为 1920×1080')
                    raw = header + handle.read(MAX_INPUT_BYTES + 1 - len(header))
                if len(raw) > MAX_INPUT_BYTES:
                    raise SamplingError('单张离线 PNG 超过 8MiB')
                declared_hash = entry.get('full_frame_sha256')
                if declared_hash is not None and hashlib.sha256(raw).hexdigest() != declared_hash:
                    raise SamplingError('离线源帧 SHA-256 与清单不符')
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            except FileNotFoundError:
                pass  # 缺失文件在 summary 中作为缺帧，不能冒充成功。
        return CaptureSample(image, entry.get('capture_timestamp'),
            entry.get('window_identity', self.identity), entry.get('sequence'),
            entry.get('capture_time_unix'), entry.get('capture_time_basis'),
            entry.get('capture_clock', self.capture_clock) or self.capture_clock, relative,
            capture_status=entry.get('capture_status'))

    def close(self):
        return True


class OutputBudget:
    def __init__(self, directory, limit):
        self.directory, self.limit, self.written = directory, limit, 0

    def write(self, relative, data, *, reserve=0):
        if self.written + len(data) + reserve > self.limit:
            raise SamplingError('已达到磁盘输出上限')
        with (self.directory / relative).open('xb') as handle:
            handle.write(data)
        self.written += len(data)


def encode_png(image):
    ok, encoded = cv2.imencode('.png', image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise SamplingError('PNG 编码失败')
    return encoded.tobytes()


def tile_label(sheet, index, text, *, error=False):
    x, y = (index % COLUMNS) * TILE_WIDTH, (index // COLUMNS) * TILE_HEIGHT
    cv2.putText(sheet, text[:65], (x + 6, y + 211), cv2.FONT_HERSHEY_SIMPLEX, .42,
                (90, 90, 240) if error else (230, 230, 230), 1)


def sample_frames(source, output, *, seconds=6., fps=4., disk_mb=DEFAULT_DISK_MB,
                  memory_mb=DEFAULT_MEMORY_MB, clock=time, minimap_mode=None,
                  map_id=None, sample_scenario=None):
    """单帧流式写盘；计划槽位、缺帧、失败与成功分别记录，不补拍凑成功数。"""
    metadata = sampling_metadata(source, minimap_mode=minimap_mode, map_id=map_id,
                                 sample_scenario=sample_scenario)
    plan_count = bounded_plan(seconds, fps)
    count = source.planned_frames if source.mode == 'offline' else plan_count
    if type(count) is not int or not 1 <= count <= MAX_FRAMES:
        raise ValueError('计划帧数必须为 1–24')
    if (type(disk_mb) is not int or not 1 <= disk_mb <= MAX_DISK_MB
            or type(memory_mb) is not int or not 1 <= memory_mb <= MAX_MEMORY_MB):
        raise ValueError('磁盘须为 1–256MiB；图像工作缓冲预算须为 1–128MiB')
    rows = math.ceil(count / COLUMNS)
    sheet_bytes = rows * TILE_HEIGHT * COLUMNS * TILE_WIDTH * 3
    # 源帧/解码/PNG 临时副本和预览的保守上界；不持有整段视频。
    workspace_bound = WIDTH * HEIGHT * 3 * 6 + sheet_bytes * 3 + 2 * MIB
    if workspace_bound > memory_mb * MIB:
        raise ValueError('图像工作缓冲预算不足；默认 96MiB 可覆盖最多 24 帧')
    reserve = sheet_bytes + 2 * MIB
    if disk_mb * MIB <= reserve:
        raise ValueError('磁盘预算不足以保留 contact sheet 和 summary')
    output = Path(output).absolute()
    if any(p.is_symlink() or getattr(p, 'is_junction', lambda: False)()
           for p in (output, *output.parents)):
        raise ValueError('输出路径不能经过符号链接或目录联接')
    protected = ('configs', 'checkpoints', 'special_kibo_outputs', 'logs', 'cache')
    if any(output.resolve().is_relative_to(PROJECT_ROOT / name) for name in protected):
        raise ValueError('输出不能写入项目运行数据目录')
    if source.mode == 'offline' and output.resolve().is_relative_to(source.directory.resolve()):
        raise ValueError('离线输出不能位于只读源目录中')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    (output / 'frames').mkdir()
    (output / 'minimap').mkdir()
    budget = OutputBudget(output, disk_mb * MIB)
    sheet = np.full((rows * TILE_HEIGHT, COLUMNS * TILE_WIDTH, 3), 28, np.uint8)
    started, started_unix = clock.perf_counter(), clock.time()
    summary = {'schema': 1, 'mode': source.mode, **metadata, 'planned_frames': count, 'saved_frames': 0,
        'duration_seconds': seconds if source.mode != 'offline' else None,
        'fps': fps if source.mode != 'offline' else None, 'started_at_unix': started_unix,
        'frame_size': [WIDTH, HEIGHT], 'minimap_bounds_xyxy': list(MINIMAP_BOUNDS),
        'limits': {'max_frames': MAX_FRAMES, 'disk_bytes': disk_mb * MIB,
                   'image_workspace_bytes': memory_mb * MIB, 'estimated_workspace_bytes': workspace_bound},
        'input_control': False, 'auto_focus': False, 'navigation_started': False,
        'temporal_detection': {'enabled': False, 'requires_user_review': True},
        'window_identity': None, 'capture_clock': None, 'frames': [], 'complete': False,
        'stop_reason': None, 'capture_closed': None, 'contact_sheet': 'contact-sheet.png'}
    previous_stamp, previous_sequence = -math.inf, None
    offline_had_identity = source.mode == 'offline' and isinstance(source.identity, dict)
    identity_set = offline_had_identity
    if offline_had_identity:
        summary['window_identity'], summary['capture_clock'] = deepcopy(source.identity), source.capture_clock
    try:
        for index in range(count):
            row = {'index': index, 'status': 'not_attempted', 'capture_timestamp': None,
                   'capture_time_unix': None, 'full_frame': None, 'minimap': None}
            summary['frames'].append(row)
            if source.mode != 'offline':
                scheduled = started + index / fps
                clock.sleep(max(0., scheduled - clock.perf_counter()))
                if clock.perf_counter() >= min(started + seconds, scheduled + 1. / fps):
                    row['status'] = 'missed_slot'
                    tile_label(sheet, index, f'{index + 1:02d} missed_slot', error=True)
                    continue
            sample = source.read()
            if (sample.identity is not None and not isinstance(sample.identity, dict)) or len(
                    json.dumps(sample.identity, ensure_ascii=False, allow_nan=False).encode('utf-8')) > 8192:
                raise SamplingError('窗口身份元数据无效或超过 8KiB')
            if (not isinstance(sample.capture_clock, str) or len(sample.capture_clock) > 128
                    or (sample.capture_time_basis is not None and (
                        not isinstance(sample.capture_time_basis, str) or len(sample.capture_time_basis) > 256))
                    or (sample.source_file is not None and len(sample.source_file) > 1024)):
                raise SamplingError('采集时间/来源元数据无效或过长')
            row.update(capture_timestamp=sample.timestamp if finite(sample.timestamp) else None,
                capture_time_unix=sample.capture_time_unix if finite(sample.capture_time_unix) else None,
                capture_time_basis=sample.capture_time_basis, capture_clock=sample.capture_clock,
                sequence=sample.sequence, window_identity=deepcopy(sample.identity), source_file=sample.source_file,
                capture_status=deepcopy(sample.capture_status))
            if not identity_set:
                summary['window_identity'], summary['capture_clock'] = deepcopy(sample.identity), sample.capture_clock
                identity_set = True
            elif sample.identity != summary['window_identity'] or sample.capture_clock != summary['capture_clock']:
                raise SamplingError('窗口身份或采集时钟域发生变化')
            if sample.sequence is not None and (type(sample.sequence) is not int or sample.sequence < 0):
                raise SamplingError('源帧序号必须为非负整数')
            image = sample.image
            if image is None:
                row['status'] = 'missing_frame'
            elif not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.shape != (HEIGHT, WIDTH, 3):
                raise SamplingError('分辨率或像素格式发生变化，须为 1920×1080 BGR uint8')
            elif not finite(sample.timestamp):
                row['status'] = 'missing_capture_timestamp'
            elif sample.timestamp <= previous_stamp:
                row['status'] = 'duplicate_timestamp' if sample.timestamp == previous_stamp else 'out_of_order_timestamp'
            elif (sample.sequence is not None and previous_sequence is not None
                  and sample.sequence <= previous_sequence):
                row['status'] = 'duplicate_sequence'
            elif source.mode != 'offline' and not -.01 <= clock.perf_counter() - sample.timestamp <= .75:
                row['status'] = 'stale_or_future_frame'
            elif source.mode != 'offline' and clock.perf_counter() > started + seconds:
                row['status'] = 'late_frame'
            else:
                left, top, right, bottom = MINIMAP_BOUNDS
                crop = image[top:bottom, left:right]
                full_png, crop_png = encode_png(image), encode_png(crop)
                if budget.written + len(full_png) + len(crop_png) + reserve > budget.limit:
                    raise SamplingError('已达到磁盘输出上限')
                full_name, crop_name = f'frames/frame-{index + 1:03d}.png', f'minimap/frame-{index + 1:03d}.png'
                budget.write(full_name, full_png, reserve=reserve)
                budget.write(crop_name, crop_png, reserve=reserve)
                x, y = (index % COLUMNS) * TILE_WIDTH, (index // COLUMNS) * TILE_HEIGHT
                sheet[y:y + 180, x:x + 320] = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
                sheet[y:y + 192, x + 320:x + 512] = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_AREA)
                row.update(status='saved', full_frame=full_name, minimap=crop_name,
                           full_frame_sha256=hashlib.sha256(full_png).hexdigest(),
                           minimap_sha256=hashlib.sha256(crop_png).hexdigest())
                summary['saved_frames'] += 1
                previous_stamp, previous_sequence = sample.timestamp, sample.sequence
                del full_png, crop_png, crop
            label = f'{index + 1:02d} t={sample.timestamp:.6f}' if row['status'] == 'saved' else f'{index + 1:02d} {row["status"]}'
            tile_label(sheet, index, label, error=row['status'] != 'saved')
            del image, sample
    except KeyboardInterrupt:
        summary['stop_reason'] = 'user_interrupted'
        if summary['frames']:
            summary['frames'][-1]['status'] = 'interrupted'
    except Exception as exc:
        summary['stop_reason'] = f'{type(exc).__name__}: {exc}'
        if summary['frames'] and summary['frames'][-1]['status'] == 'not_attempted':
            summary['frames'][-1]['status'] = 'rejected'
            summary['frames'][-1]['reason'] = summary['stop_reason']
    finally:
        try:
            summary['capture_closed'] = source.close() is not False
            if not summary['capture_closed']:
                summary['stop_reason'] = summary['stop_reason'] or 'capture_close_unconfirmed'
        except Exception as exc:
            summary['capture_closed'] = False
            summary['stop_reason'] = summary['stop_reason'] or f'capture_close_failed: {exc}'
    for index in range(len(summary['frames']), count):
        summary['frames'].append({'index': index, 'status': 'not_attempted',
            'capture_timestamp': None, 'capture_time_unix': None, 'full_frame': None, 'minimap': None})
    for row in summary['frames']:
        if row['status'] != 'saved':
            tile_label(sheet, row['index'], f'{row["index"] + 1:02d} {row["status"]}', error=True)
    summary['complete'] = summary['saved_frames'] == count and summary['stop_reason'] is None
    summary['missing_frames'] = count - summary['saved_frames']
    summary['finished_at_unix'] = clock.time()
    budget.write('contact-sheet.png', encode_png(sheet), reserve=MAX_MANIFEST_BYTES)
    summary['image_bytes_written'] = budget.written
    budget.write('summary.json', json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8'))
    return summary


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = result.add_mutually_exclusive_group()
    modes.add_argument('--real', action='store_true', help='显式只读采集已绑定游戏窗口；必须指定 --hwnd')
    modes.add_argument('--offline', type=Path, help='只读整理含 frames.json 或 summary.json 的已有帧目录')
    result.add_argument('--backend', choices=('wgc', 'gdi', 'bitblt'), default='wgc',
                        help='真实采样整轮后端；默认wgc，gdi/bitblt为显式替代，不自动混用')
    window = result.add_mutually_exclusive_group()
    window.add_argument('--hwnd', type=lambda value: int(value, 0), help='已绑定游戏 HWND，支持十进制或 0x 十六进制')
    window.add_argument('--auto-window', action='store_true', help='显式只读选择唯一AzurPromilia窗口，不聚焦')
    result.add_argument('--output', type=Path, help='全新输出目录；已存在即拒绝')
    result.add_argument('--seconds', type=float, default=6., help='最多 6 秒（默认 6）')
    result.add_argument('--fps', type=float, default=4., help='最多 4fps（默认 4）')
    result.add_argument('--disk-mb', type=int, default=DEFAULT_DISK_MB, help='总磁盘预算 MiB（默认 192，最大 256）')
    result.add_argument('--memory-mb', type=int, default=DEFAULT_MEMORY_MB,
                        help='图像工作缓冲预算 MiB（默认 96，最大 128；不含解释器/库常驻内存）')
    result.add_argument('--recognize', choices=('existing', 'shadow', 'eggtrial'),
                        help='显式采样后识别；一次只选一个，默认不识别')
    result.add_argument('--data-root', type=Path, help='显式地图/本地模型来源，只读且不加载配置')
    result.add_argument('--minimap-mode', choices=MINIMAP_MODES, default=None,
                        help='用户声明的小地图朝向；默认未知，不校验或更改游戏设置')
    result.add_argument('--map-id', help='采样的地图声明；识别时指定 assets/map/<map-id>.json')
    result.add_argument('--sample-scenario', choices=SAMPLE_SCENARIOS, default=None,
                        help='可选人工采样场景分类，不自动转镜头或移动')
    result.add_argument('--model-ref', default='', help='shadow/eggtrial 必填本地模型标识')
    result.add_argument('--result-root', type=Path, help='尚不存在的独占识别结果 data-root')
    result.add_argument('--replay-only', action='store_true',
                        help='与 --offline --recognize 同用，直接只读处理已有采样，不重写原帧')
    return result


def main(argv=None):
    arguments = parser()
    args = arguments.parse_args(argv)
    if args.real and args.hwnd is None and not args.auto_window:
        arguments.error('--real 必须指定 --hwnd 或显式 --auto-window')
    if (args.hwnd is not None or args.auto_window) and not args.real:
        arguments.error('--hwnd/--auto-window 仅用于 --real')
    if args.recognize:
        if args.data_root is None or not args.map_id:
            arguments.error('--recognize 必须显式提供 --data-root 和 --map-id')
        if args.recognize != 'existing' and not args.model_ref:
            arguments.error('shadow/eggtrial 必须提供 --model-ref')
        if args.recognize == 'existing' and args.model_ref:
            arguments.error('existing 不接受 --model-ref')
    elif args.data_root or args.model_ref or args.result_root or args.replay_only:
        arguments.error('识别参数必须与 --recognize 一起使用')
    if args.replay_only and (args.offline is None or args.output is not None):
        arguments.error('--replay-only 需要 --offline 且不接受 --output')
    try:
        bounded_plan(args.seconds, args.fps)
    except ValueError as exc:
        arguments.error(str(exc))
    output = args.output or PROJECT_ROOT / 'out' / 'egg-frame-samples' / (
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8])
    source = None
    try:
        # 先读清单声明、拒绝冲突与旧链不支持的模式，再创建捕获或输出。
        metadata = sampling_metadata(minimap_mode=args.minimap_mode, map_id=args.map_id,
                                     sample_scenario=args.sample_scenario)
        if args.offline is not None:
            source = OfflineSource(args.offline)
            metadata = sampling_metadata(source, minimap_mode=args.minimap_mode, map_id=args.map_id,
                                         sample_scenario=args.sample_scenario)
        if args.recognize and metadata['minimap_mode'] == 'camera_up':
            raise ValueError('旧 --recognize 链仅支持 north_up/unknown；camera_up 请使用独立实验回放工具')
        if metadata['minimap_mode'] == 'camera_up' and args.offline is None:
            print('camera_up 仅记录用户声明，未经验证：请用户自行把游戏小地图设置为“镜头朝向”；'
                  'A 方案需要“锁定方向”。工具不切设置、不转镜头、不移动。'
                  '4Hz 采样用于几何分析，不能承诺控制延迟。', file=sys.stderr)
        cv2.setNumThreads(1)
        recognition_source = args.offline if args.replay_only else output
        if args.recognize:
            if str(PROJECT_ROOT) not in sys.path:
                sys.path.insert(0, str(PROJECT_ROOT))
            from src.perception.sampled_discovery import recognize_samples, validate_request
            result_root = args.result_root or PROJECT_ROOT / 'out' / 'egg-discoveries' / (
                datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8])
            validate_request(recognition_source, result_root, mode=args.recognize,
                             data_root=args.data_root, map_id=args.map_id, model_ref=args.model_ref)
            if args.offline:
                # 整理模式同样不允许把识别结果写进旧源。
                validate_request(args.offline, result_root, mode=args.recognize,
                                 data_root=args.data_root, map_id=args.map_id, model_ref=args.model_ref)
        if not args.replay_only:
            if source is None:
                hwnd = unique_game_hwnd(game_window_candidates()) if args.auto_window else args.hwnd
                source = RealSource(hwnd, backend=args.backend) if args.real else MockSource()
            result = sample_frames(source, output, seconds=args.seconds, fps=args.fps,
                                   disk_mb=args.disk_mb, memory_mb=args.memory_mb,
                                   minimap_mode=metadata['minimap_mode'], map_id=metadata['map_id'],
                                   sample_scenario=metadata['sample_scenario'])
            print(json.dumps({'output': str(output.absolute()), 'mode': result['mode'],
                'saved_frames': result['saved_frames'], 'planned_frames': result['planned_frames'],
                'complete': result['complete'], 'stop_reason': result['stop_reason']}, ensure_ascii=False))
            if not args.recognize:
                return 0 if result['complete'] else 2
            # 捕获关闭未确认时不能与推理重叠；其它缺帧可处理已保存部分并明确未完成。
            if result.get('capture_closed') is not True or result.get('stop_reason') == 'user_interrupted':
                return 2
            source = None  # sample_frames 已执行 close，避免处理后再次操作捕获。
        report = recognize_samples(recognition_source, result_root, mode=args.recognize,
            data_root=args.data_root, map_id=args.map_id, model_ref=args.model_ref)
        print(json.dumps({'result_root': report['result_root'], 'run_directory': report['run_directory'],
            'kind': report['kind'], 'status': report['status'], 'error': report['error'],
            'counts': report['counts']}, ensure_ascii=False))
        return 0 if report['processing_status'] == 'complete' else 2
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'采样/识别未完成：{exc}', file=sys.stderr)
        return 2
    finally:
        if source is not None:
            source.close()


if __name__ == '__main__':
    raise SystemExit(main())
