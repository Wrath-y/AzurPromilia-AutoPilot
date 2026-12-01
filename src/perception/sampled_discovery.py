"""有界采样的显式后处理；复用生产发现链，不构造 Runtime 或输入通道。

时钟映射沿用 out/perception-trial-20261109/replay_live_provider.py：原始源时间
加原帧龄加当前帧真实计算耗时。仅供非实时回放，绝不表示实时采集性能。
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import stat
import threading
import time
from uuid import uuid4

from .selection import EXISTING, MODES, MODE_KEY, MODEL_KEY, POLICY

MIB = 1024 * 1024
MAX_JSON = MIB
MAX_IMAGE = 8 * MIB
MAX_RESULT = 256 * MIB
MAX_FRAMES = 24
WAIT_SECONDS = 5.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
THREAD_VARIABLES = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM', 'BLIS_NUM_THREADS',
                    'VECLIB_MAXIMUM_THREADS')


def safe_path(value):
    path = Path(value)
    if '..' in path.parts or '\x00' in str(path):
        raise ValueError('路径不允许父目录跳转或空字符')
    path = path.absolute()
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('路径不能经过链接或目录联接')
    return path


def source_file(directory, relative):
    if (not isinstance(relative, str) or not relative or len(relative) > 1024
            or ':' in relative or '\\' in relative or PureWindowsPath(relative).drive
            or Path(relative).is_absolute() or '..' in Path(relative).parts):
        raise ValueError('来源必须是目录内的相对文件路径')
    path = safe_path(directory / relative)
    if not path.is_relative_to(directory):
        raise ValueError('来源文件越界')
    return path


def read_bytes(path, limit):
    path = safe_path(path)
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError('来源必须是普通文件')
    with path.open('rb') as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f'来源文件超过 {limit} 字节上限')
    return raw


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, value):
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode('utf-8')
    if len(raw) > 4 * MIB:
        raise ValueError('结果 JSON 超过 4MiB')
    with path.open('xb') as stream:
        stream.write(raw)


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('来源时间和比例必须为有限原始数字')
    return value


@contextmanager
def computation_limits():
    """仅后处理阶段限单核/低优先级；直接 Python 入口同样生效，退出恢复。"""
    import cv2
    import psutil
    process = psutil.Process()
    affinity, priority = process.cpu_affinity(), process.nice()
    environment = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    threads = cv2.getNumThreads()
    try:
        if os.name != 'nt':
            raise RuntimeError('此入口的可恢复低优先级合同需要 Windows')
        process.cpu_affinity([affinity[0]])
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        for name in THREAD_VARIABLES:
            os.environ[name] = '1'
        cv2.setNumThreads(1)
        yield
    finally:
        try:
            process.cpu_affinity(affinity)
        finally:
            try:
                process.nice(priority)
            finally:
                cv2.setNumThreads(threads)
                for name, value in environment.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value


class ReplayClock:
    """固定 journal 墙钟映射；provider/processor/session 使用真实单帧 elapsed。"""
    def __init__(self, *, computing=False, host=time):
        self.computing, self.host = computing, host
        self.lock = threading.Lock()
        self.stamp = self.wall = self.age = self.anchor = 0.

    def set_frame(self, entry):
        with self.lock:
            self.stamp, self.wall = entry['capture_timestamp'], entry['capture_time_unix']
            self.age = (entry.get('capture_status') or {}).get('frame_age_ms', 0.) / 1000.
            self.anchor = self.host.perf_counter()

    def _elapsed(self):
        return self.age + self.host.perf_counter() - self.anchor if self.computing else 0.

    def perf_counter(self):
        with self.lock:
            return self.stamp + self._elapsed()

    def time(self):
        with self.lock:
            return self.wall + self._elapsed()


def validate_request(source, output, *, mode, data_root, map_id, model_ref=''):
    from src.inference.local_models import _identifier
    if mode not in MODES:
        raise ValueError('必须显式选择一个 existing/shadow/eggtrial')
    _identifier(map_id)
    if mode == EXISTING:
        if model_ref:
            raise ValueError('existing 不接受模型标识')
    else:
        _identifier(model_ref)
    source, output, data_root = map(safe_path, (source, output, data_root))
    if output.exists():
        raise FileExistsError('结果根已存在，拒绝覆盖')
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('结果根与采样源必须分离')
    protected = ('configs', 'checkpoints', 'special_kibo_outputs', 'logs', 'cache', 'assets', 'models')
    if any(output.is_relative_to(root / part) for root in (PROJECT_ROOT, data_root) for part in protected):
        raise ValueError('结果根不能位于既有配置、地图、模型或运行数据目录')
    if output == data_root or data_root.is_relative_to(output):
        raise ValueError('结果根不能覆盖来源 data-root')
    return source, output, data_root


def validate_png(raw):
    if (len(raw) < 33 or raw[:16] != b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'
            or int.from_bytes(raw[16:20], 'big') != 1920 or int.from_bytes(raw[20:24], 'big') != 1080):
        raise ValueError('来源须为 8MiB 内的 1920×1080 PNG')


def read_sources(source, *, expected_orientation=None):
    raw = read_bytes(source / 'summary.json', MAX_JSON)
    doc = json.loads(raw)
    if isinstance(doc, dict):
        mode = doc.get('minimap_mode')
        if expected_orientation is not None:
            if mode != expected_orientation:
                raise ValueError('来源小地图模式与独立回放入口不符，不能补造或覆盖原声明')
        elif mode not in (None, 'unknown', 'north_up'):
            raise ValueError('现有蛋回放只支持北向固定/历史未知来源；camera_up须用独立D回放')
    rows = doc.get('frames') if isinstance(doc, dict) else None
    if (not isinstance(rows, list) or not 1 <= len(rows) <= MAX_FRAMES
            or doc.get('frame_size') != [1920, 1080]
            or type(doc.get('planned_frames')) is not int
            or doc['planned_frames'] != len(rows)):
        raise ValueError('采样清单须为 1–24 个时隙、1920×1080 原帧')
    entries, hashes, previous, sequence = [], {}, -math.inf, -1
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('帧记录必须为对象')
        if row.get('status') != 'saved':
            continue
        stamp = number(row.get('capture_timestamp'))
        wall = number(row.get('capture_time_unix'))  # 无历史墙钟不能造新时间供正式发现使用。
        if stamp < 0 or wall <= 0:
            raise ValueError('来源采集时间无效')
        age = number((row.get('capture_status') or {}).get('frame_age_ms', 0.))
        seq = row.get('sequence')
        if (stamp <= previous or age < 0 or row.get('capture_clock', doc.get('capture_clock')) != 'perf_counter'
                or row.get('window_identity', doc.get('window_identity')) != doc.get('window_identity')
                or (seq is not None and (type(seq) is not int or seq < 0 or seq <= sequence))):
            raise ValueError('来源时间、序号、时钟或窗口身份不一致')
        if entries and (wall <= entries[-1]['capture_time_unix']
                        or abs((wall - entries[-1]['capture_time_unix']) - (stamp - previous)) > .01):
            raise ValueError('来源墙钟与源时间间隔不一致')
        relative = row.get('full_frame')
        payload = read_bytes(source_file(source, relative), MAX_IMAGE)
        validate_png(payload)
        sha = digest(payload)
        declared = row.get('full_frame_sha256')
        if declared is not None and declared != sha:
            raise ValueError('源帧 SHA-256 与采样清单不符')
        if relative in hashes:
            raise ValueError('采样不能重复引用同一源帧文件')
        hashes[relative] = sha
        previous, sequence = stamp, sequence if seq is None else seq
        entries.append(row)
    if (not entries or type(doc.get('saved_frames')) is not int or len(entries) != doc['saved_frames']
            or entries[-1]['capture_timestamp'] - entries[0]['capture_timestamp'] > 6.):
        raise ValueError('已保存帧数无效或来源采样跨度超过 6 秒')
    return doc, entries, digest(raw), hashes


def read_frame(source, row, expected):
    import cv2
    import numpy as np
    raw = read_bytes(source_file(source, row['full_frame']), MAX_IMAGE)
    if digest(raw) != expected:
        raise ValueError('源帧在识别期间改变')
    validate_png(raw)
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.dtype != np.uint8 or frame.shape != (1080, 1920, 3):
        raise ValueError('来源 PNG 无法解码为完整 BGR 帧')
    return frame


def map_metadata(data_root, map_id):
    from src.map.map_data import _parse_map
    path = source_file(data_root, f'assets/map/{map_id}.json')
    raw = read_bytes(path, MAX_JSON)
    doc = json.loads(raw)
    if (not isinstance(doc, dict) or not isinstance(doc.get('boundary'), list)
            or not 3 <= len(doc['boundary']) <= 512
            or not isinstance(doc.get('bosses', []), list) or len(doc.get('bosses', [])) > 128):
        raise ValueError('地图元数据无效或超过边界/Boss 数量上限')
    minimal = {key: doc[key] for key in ('name', 'boundary', 'world_size', 'minimap', 'bosses') if key in doc}
    world = _parse_map(minimal, path)
    # 重新装配白名单，避免把未知元数据或任意路径复制到结果根。
    minimal = dict(name=world.name, boundary=world.boundary, world_size=world.world_size,
                   minimap=dict(radius_m=world.minimap.radius_m, discover_m=world.minimap.discover_m,
                                forget_m=world.minimap.forget_m, rotate_with_player=world.minimap.rotate_with_player),
                   bosses=world.bosses)
    base = doc.get('base_image')
    available = source_file(path.parent, base).is_file() if base else False
    return minimal, world, dict(source=str(path), sha256=digest(raw), basemap_copied=False,
                                basemap_source_present=available, basemap_status='not_copied' if available else 'missing_or_unspecified')


def flush_journal(journal, directory):
    # 先以未压缩图像上界核算，避免生产 writer 写完后才发现磁盘超预算。
    pending = [frame for _, frame in journal._egg_pending_evidence]
    pending += [image for pair in journal.sightings._pending_evidence.values() for image in pair]
    pending += [image for _, image, _ in journal.snapshots._pending if image is not None]
    paths = list(directory.rglob('*'))
    if (len(paths) > 1024 or len(journal.eggs) > 64 or len(journal.sightings.records) > 64
            or sum(p.stat().st_size for p in paths if p.is_file())
            + sum(image.nbytes + 65536 for image in pending) + 16 * MIB > MAX_RESULT):
        raise ValueError('识别证据超过本轮 64 条记录/256MiB 输出预算')
    journal.flush()
    if journal._egg_dirty or journal.sightings.write_error or journal.snapshots.write_error:
        raise OSError('生产发现记录或证据落盘失败')


def recognize_samples(source, output, *, mode, data_root, map_id, model_ref='', units_per_meter=3.2768):
    """捕获已关闭后调用；源只读，返回标准 run summary，失败不回退旧模式。"""
    source, output, data_root = validate_request(source, output, mode=mode, data_root=data_root,
                                               map_id=map_id, model_ref=model_ref)
    if not 0 < number(units_per_meter) <= 1000:
        raise ValueError('units_per_meter 须为 0–1000 内正数')
    with computation_limits():
        return _recognize(source, output, mode, data_root, map_id, model_ref, units_per_meter)


def _recognize(source, output, mode, data_root, map_id, model_ref, units):
    from src.image.actual_special_kibo import ActualSpecialKiboDetector
    from src.inference.local_models import resolve_selection
    from src.map.boss_sites import boss_sites
    from src.map.fixed_sites import load_fixed_sites, merge_boss_sites
    from src.map.discovery_journal import DiscoveryJournal
    from src.map.special_kibo_sightings import SpecialKiboSightings
    from .egg_trial import EggTrialProcessor, EggTrialProvider
    from .trial_session import EggTrialSession

    class CountedJournal(DiscoveryJournal):
        observed = 0

        def record_eggs(self, detections, frame, **context):
            if len(detections) > 32 or len(self.eggs) + len(detections) > 64:
                raise ValueError('本轮蛋候选/记录超过有界证据容量')
            applied = super().record_eggs(detections, frame, **context)
            self.observed += applied  # 当前 API 返回实际 observe 数；不拿候选数冒充。
            return applied

    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    run_id = 'readonly-' + uuid4().hex
    directory = output / 'checkpoints' / 'short_full_patrol' / run_id
    directory.mkdir(parents=True)
    (directory / 'egg_evidence').mkdir()
    report = dict(schema=1, run_id=run_id, map_id=map_id, mode=mode, kind='readonly-sampling/replay',
        replay_non_realtime=True, navigation_started=False, input_control=False, auto_focus=False,
        status='incomplete', error=None, started_at=time.time(), units_per_meter=units,
        pose=None, pose_error=None, pose_verified=False, source_directory=str(source),
        result_root=str(output), run_directory=str(directory), processed_source_frames=0,
        counts={}, closed_cleanly=True, source_unchanged=False, accuracy=None,
        limits=dict(max_frames=MAX_FRAMES, max_source_seconds=6., max_result_bytes=MAX_RESULT,
                    wait_per_frame_seconds=WAIT_SECONDS, close_seconds=.5, numerical_threads=1, logical_cpus=1),
        clock_mapping=dict(captured_at='original capture_timestamp; unchanged',
            journal='original capture_timestamp + original capture_time_unix, fixed per frame',
            computation='source stamp + recorded frame_age_ms/1000 (absent: 0) + host_elapsed_this_frame',
            excludes='PNG decode, previous frame wait/output; non-realtime replay only', policy=dict(POLICY)),
        scope='采集、提交、处理完成、消费和确认观测是不同计数；未定位感知批次不是蛋个体数。')
    write_json(directory / 'eggs.json', dict(schema=1, map_id=map_id, units_per_meter=units, eggs=[]))
    processor = provider = session = journal = snapshot = None
    entries, hashes, source_sha, source_doc = [], {}, None, None
    started = time.perf_counter()
    try:
        source_doc, entries, source_sha, hashes = read_sources(source)
        report.update(source_summary_sha256=source_sha, source_images_sha256=hashes,
                      sampling_complete=source_doc.get('complete') is True,
                      sampling_stop_reason=source_doc.get('stop_reason'), source_mode=source_doc.get('mode'))
        write_json(directory / 'source-manifest.json', source_doc)
        minimal, world, metadata = map_metadata(data_root, map_id)
        (output / 'assets' / 'map').mkdir(parents=True)
        write_json(output / 'assets' / 'map' / f'{map_id}.json', minimal)
        report['map_metadata'] = metadata
        fixed_catalog = load_fixed_sites(data_root, map_id)
        report['fixed_site_catalog'] = {key: fixed_catalog.get(key)
            for key in ('status', 'reason', 'fingerprint', 'coverage')}
        if fixed_catalog['status'] == 'ok':
            # 只复制校验通过的当前地图目录到本次新结果根，供既有发现页查看参考点。
            fixed_dir = output / 'assets' / 'map' / 'fixed_sites'
            fixed_dir.mkdir()
            write_json(fixed_dir / f'{map_id}.json', dict(schema=1, map_id=map_id,
                source=fixed_catalog['source'], projection=fixed_catalog['projection'],
                coverage=fixed_catalog['coverage'], sites=fixed_catalog['sites']))
        snapshot = resolve_selection(data_root, {MODE_KEY: mode, MODEL_KEY: model_ref})
        report['selection'] = snapshot
        recorded, computing = ReplayClock(), ReplayClock(computing=True)
        sightings = SpecialKiboSightings(directory / 'special_icons', map_id=map_id,
                                         units_per_meter=units, radius_m=world.minimap.radius_m, candidates=())
        journal = CountedJournal(detector=ActualSpecialKiboDetector(), sightings=sightings,
            egg_path=directory / 'eggs.json', map_id=map_id, units_per_meter=units,
            radius_m=world.minimap.radius_m, report=report, log=lambda *a, **k: None,
            ocr=lambda *a, **k: [], show_count=lambda *a: None, clock=recorded,
            boss_sites=merge_boss_sites(boss_sites(map_id, world), fixed_catalog), fixed_catalog=fixed_catalog)
        report['ocr'] = 'disabled_no_labels'
        if mode != EXISTING:
            processor = EggTrialProcessor(snapshot['model_path'], clock=computing)
            if not processor.initialize():
                raise RuntimeError(f'模型初始化失败：{processor.status}')
            if processor.status['manifest_sha256'] != snapshot['model_identity']['manifest_sha256']:
                raise RuntimeError('初始化模型清单身份发生变化')
            provider = EggTrialProvider(processor, run_id=run_id, clock=computing)
            session = EggTrialSession(snapshot, provider, run_id=run_id, clock=computing)
        for index, row in enumerate(entries):
            frame = read_frame(source, row, hashes[row['full_frame']])
            if provider is not None and provider.snapshot(full=False)['inflight']:
                raise RuntimeError('上帧尚未消费，禁止切换回放时钟')
            recorded.set_frame(row)
            computing.set_frame(row)
            context = dict(force=True, pose=None, pose_error=None, pose_verified=False,
                frame_stamp=row['capture_timestamp'], frame_id=f'{source_sha[:24]}-{index}',
                route_id='readonly-sampling')
            if session is None:
                journal.capture(frame, run_id=run_id, **context)
            else:
                session.capture(journal, frame, **context)
                deadline = time.perf_counter() + WAIT_SECONDS
                while True:
                    session.poll(journal)
                    state = session.diagnostics(full=False)
                    if state['status'] == 'unavailable':
                        raise RuntimeError(f'模型识别失败：{state["reason"]}')
                    if not state['provider']['inflight']:
                        break
                    if time.perf_counter() >= deadline:
                        raise TimeoutError('单帧等待超过 5 秒；未放宽生产时效/计算预算')
                    time.sleep(.005)
            flush_journal(journal, directory)
            report['processed_source_frames'] += 1
            del frame
        report['status'] = 'complete' if report['sampling_complete'] else 'incomplete'
        if not report['sampling_complete']:
            report['error'] = '来源采样不完整，结果仅覆盖已保存帧'
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status='incomplete', error=f'{type(exc).__name__}: {exc}'[:2000])
    finally:
        try:
            report['closed_cleanly'] = (session.close(timeout=.5) if session is not None
                                       else processor.close() is not False if processor is not None else True)
            if not report['closed_cleanly']:
                raise RuntimeError('工作器关闭未确认')
            if session is not None:
                session.flush(directory)
            if journal is not None:
                flush_journal(journal, directory)
        except Exception as exc:
            report.update(status='incomplete', error=f'{report["error"] or ""}; {type(exc).__name__}: {exc}')
        trial_dir = directory / 'perception_trial'
        if not (trial_dir / 'summary.json').exists():
            trial_dir.mkdir(exist_ok=True)
            write_json(trial_dir / 'summary.json', dict(mode=mode, status='unavailable' if mode != EXISTING else 'closed',
                reason=report['error'], events=[], counts={}, model=(snapshot or {}).get('model_identity'),
                policy=dict(POLICY), replay_non_realtime=True))
        try:
            if source_sha is not None:
                report['source_unchanged'] = (digest(read_bytes(source / 'summary.json', MAX_JSON)) == source_sha
                    and all(digest(read_bytes(source_file(source, name), MAX_IMAGE)) == sha for name, sha in hashes.items()))
                if not report['source_unchanged']:
                    raise ValueError('来源清单或原图在处理期间改变')
            if snapshot is not None:
                final = resolve_selection(data_root, {MODE_KEY: mode, MODEL_KEY: model_ref})
                if final != snapshot:
                    raise ValueError('模型来源在处理期间改变')
            metadata = report.get('map_metadata')
            if metadata and digest(read_bytes(Path(metadata['source']), MAX_JSON)) != metadata['sha256']:
                raise ValueError('来源地图元数据在处理期间改变')
        except Exception as exc:
            report.update(status='incomplete', error=f'{report["error"] or ""}; {type(exc).__name__}: {exc}')
        diagnostics = session.diagnostics() if session is not None and report['closed_cleanly'] else {}
        if diagnostics:
            report['perception_trial'] = session.diagnostics(full=False)
        counts = diagnostics.get('counts', {})
        processed = diagnostics.get('provider', {}).get('diagnostics', {}).get('counts', {})
        report['counts'] = dict(collected_frames=(source_doc or {}).get('saved_frames', 0),
            offered_frames=counts.get('submitted', 0) + counts.get('not_submitted', 0),
            submitted_frames=counts.get('submitted', 0), processor_complete_frames=processed.get('processed', 0),
            consumed_frames=counts.get('consumed', 0), confirmed_observations=counts.get('model_confirmed_observations', 0),
            applied_model_observations=counts.get('applied_confirmed', 0),
            recorded_egg_observations=journal.observed if journal else 0, formal_egg_records=len(journal.eggs) if journal else 0)
        report.update(processing_finished_at_unix=time.time(), processing_elapsed_seconds=time.perf_counter() - started,
                      duration_note='6 秒仅为采集窗口上限；处理、模型初始化、关闭和落盘另计。')
        report['processing_status'] = report['status']
        report['status'] = 'readonly_sampling_' + report['processing_status']
        report['recognition_finalized'] = True
        # finalized 是既有巡航终态契约；本报告只完成识别，不能占据巡航上一轮结果。
        report['finalized'] = False
        write_json(directory / 'summary.json', report)
    return report
