"""felis/202 特征缓存有界离线对照；固定连续12张＋均匀12张去重，不重复挑最快。

只读已有 Recorder ROI/trace/走廊，仅创建本项目 out 下的新目录。
准确率未知，无实机、无独立真值；计时不是精确端到端基准。
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import fields
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

# 即使调用者忘记 -B，也不因本工具导入而改写项目中的字节码。
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024
CACHE_BYTES = 8 * MIB
NAMES = ('A_sift', 'cache_off', 'cache_on')
COUNTERS = ('hits', 'misses', 'invalidations', 'budget_bypasses', 'disabled')


def resource_limits():
    """在 numpy/cv2/定位器导入前强制资源限制，失败即停止。"""
    if os.name != 'nt':
        raise RuntimeError('本工具要求 Windows Job、单核和 BelowNormal，其他平台不执行')
    if any(name in sys.modules for name in ('numpy', 'cv2')):
        raise RuntimeError('请以独立进程运行，不能在已导入 numpy/cv2 的进程中调用')
    for key in ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OPENBLAS_NUM_THREADS',
                'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMEXPR_MAX_THREADS',
                'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENCV_FOR_THREADS_NUM'):
        os.environ[key] = '1'
    os.environ['OPENCV_IO_MAX_IMAGE_PIXELS'] = '16000000'
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tools.offline_resources import limit_process_memory
    memory = limit_process_memory(768)
    if not memory.get('enforced'):
        raise RuntimeError('Windows Job 内存限制未生效')

    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessAffinityMask.argtypes = [wintypes.HANDLE,
        ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    kernel.GetProcessAffinityMask.restype = wintypes.BOOL
    kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    kernel.SetProcessAffinityMask.restype = wintypes.BOOL
    kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.SetPriorityClass.restype = wintypes.BOOL
    kernel.GetPriorityClass.argtypes = [wintypes.HANDLE]
    kernel.GetPriorityClass.restype = wintypes.DWORD
    process = kernel.GetCurrentProcess()
    allowed, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(process, ctypes.byref(allowed), ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    single = allowed.value & -allowed.value
    if not single or not kernel.SetProcessAffinityMask(process, single):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.SetPriorityClass(process, 0x4000):  # BELOW_NORMAL_PRIORITY_CLASS
        raise ctypes.WinError(ctypes.get_last_error())
    if (not kernel.GetProcessAffinityMask(process, ctypes.byref(allowed), ctypes.byref(system))
            or allowed.value != single or kernel.GetPriorityClass(process) != 0x4000):
        raise RuntimeError('单逻辑CPU/BelowNormal限制未生效')
    return dict(memory=memory, affinity_mask=single, logical_cpus=1,
                priority='BelowNormal', numerical_threads=1)


def safe_path(value):
    path = Path(value).absolute()
    for part in (path, *path.parents):
        if part.is_symlink() or getattr(part, 'is_junction', lambda: False)():
            raise ValueError('路径不能经过符号链接或目录联接')
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('本工具只读取本项目内的既有素材')
    return path


def bounded_bytes(path, budget):
    path = safe_path(path)
    if not path.is_file() or path.stat().st_size > budget:
        raise ValueError(f'文件缺失或超出读取预算：{path.name}')
    with path.open('rb') as source:
        data = source.read(budget + 1)
    if len(data) > budget:
        raise ValueError(f'文件读取时超出预算：{path.name}')
    return data


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def read_sources(run, corridor_path):
    """沿用 replay_localization_modules 的 felis/202、预算和原记录先验合同。"""
    run, corridor_path = safe_path(run), safe_path(corridor_path)
    paths = dict(summary=run / 'summary.json', corridor_metadata=corridor_path.with_suffix('.json'),
                 corridor=corridor_path)
    raw_report = bounded_bytes(paths['summary'], 8 * MIB)
    raw_meta = bounded_bytes(paths['corridor_metadata'], MIB)
    report, meta = json.loads(raw_report), json.loads(raw_meta)
    if not isinstance(report, dict) or not isinstance(meta, dict):
        raise ValueError('summary/走廊元数据必须是JSON对象')
    if str(meta.get('route_id')) != '202' or report.get('map_id') != 'felis':
        raise ValueError('仅接受已核对的felis/202素材')
    routes = report.get('planned_routes')
    route = routes[0] if isinstance(routes, list) and routes else {}
    points, expected = route.get('waypoints', []), meta.get('waypoints', [])
    if (str(route.get('route_id')) != '202' or not points or len(points) != len(expected)
            or any(not all(finite_number(v) for v in (p['x'], p['y'], *xy))
                   or len(xy) != 2 or math.dist((p['x'], p['y']), xy) > 1e-6
                   for p, xy in zip(points, expected))):
        raise ValueError('报告航线与走廊来源不一致')
    units = report.get('units_per_meter')
    if not finite_number(units) or units <= 0:
        raise ValueError('报告没有有效米制比例')
    traces = list((run / 'autopilot').glob('route_202_*/trace.jsonl'))
    if len(traces) != 1:
        raise ValueError('需要唯一202 trace')
    paths['trace'] = safe_path(traces[0])
    raw_trace = bounded_bytes(paths['trace'], 16 * MIB)
    ticks, images = [], []
    for line_number, line in enumerate(raw_trace.splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError('trace行必须是JSON对象')
        if row.get('type') == 'tick':
            ticks.append({key: row.get(key) for key in ('t', 'stamp', 'x', 'y')})
            ticks[-1]['trace_line'] = line_number
        elif row.get('type') == 'img':
            images.append({key: row.get(key) for key in ('captured_at', 'file', 'scale')})
            images[-1]['trace_line'] = line_number
    if not images:
        raise ValueError('没有保存ROI')
    continuous = list(range(min(12, len(images))))
    count = min(12, len(images))
    uniform = [round(i * (len(images) - 1) / max(1, count - 1)) for i in range(count)]
    indexes = sorted(set(continuous + uniform))
    if len(indexes) > 24:
        raise ValueError('固定样本不能超过24帧')
    selected, encoded_rois = [], {}
    for index in indexes:
        image = images[index]
        stamp, filename, scale = image['captured_at'], image['file'], image['scale']
        if (not isinstance(filename, str) or not filename or filename in ('.', '..')
                or Path(filename).name != filename or any(c in filename for c in ('/', '\\', ':'))):
            raise ValueError('ROI路径必须是直接文件名')
        if not finite_number(stamp) or not finite_number(scale) or scale <= 0:
            raise ValueError('ROI源时间或比例无效')
        data = bounded_bytes(paths['trace'].parent / filename, MIB)
        encoded_rois[index] = data
        # 与原回放一致，选择文件顺序中最后一条合格前序tick，不用本次Fix造先验。
        previous = next((tick for tick in reversed(ticks)
                         if finite_number(tick['stamp']) and finite_number(tick['t'])
                         and tick['stamp'] <= tick['t'] < stamp), None)
        sample = dict(image_index=index, file=filename, trace_line=image['trace_line'],
                      captured_at=stamp, scale=scale, sha256=sha256(data),
                      groups=[name for name, group in (('continuous', continuous), ('uniform', uniform))
                              if index in group], status='ready')
        if previous is None or stamp - previous['t'] > .75:
            sample.update(status='skipped', reason='missing_previous_prior')
        elif not all(finite_number(previous[k]) for k in ('x', 'y')):
            sample.update(status='skipped', reason='invalid_previous_prior')
        else:
            sample.update(prior=[previous['x'], previous['y']], prior_from=previous['t'],
                          prior_source_frame_at=previous['stamp'], prior_trace_line=previous['trace_line'],
                          prior_tick_age=stamp - previous['t'],
                          prior_source_frame_age=stamp - previous['stamp'],
                          prior_basis='previous recorded estimate; not truth')
        selected.append(sample)
    encoded_corridor = bounded_bytes(corridor_path, 32 * MIB)
    sources = {key: dict(path=str(path), sha256=sha256(data)) for key, path, data in (
        ('summary', paths['summary'], raw_report), ('trace', paths['trace'], raw_trace),
        ('corridor_metadata', paths['corridor_metadata'], raw_meta),
        ('corridor', corridor_path, encoded_corridor))}
    sampling = dict(policy='first_12_plus_uniform_12_sorted_unique_no_backfill',
                    source_image_count=len(images), continuous_indexes=continuous,
                    uniform_indexes=uniform, selected_indexes=indexes, selected_count=len(indexes),
                    max_frames=24, fixed_before_prepare=True,
                    prior_age_basis='captured_at - previous tick.t <= 0.75 seconds', samples=selected)
    return meta, units, encoded_corridor, encoded_rois, sources, sampling


def build_corridor(encoded, meta, units, cv2, np, corridor_class):
    """保持原回放半像素 affine 与 INTER_AREA，另在分配前检查尺寸预算。"""
    x0, y0, x1, y1 = meta['bbox_px']
    sw, sh = meta['source']['width'], meta['source']['height']
    world_width = meta['world_size'][0]
    if (any(type(v) is not int for v in (x0, y0, x1, y1, sw, sh))
            or not 0 <= x0 < x1 <= sw or not 0 <= y0 < y1 <= sh
            or (x1 - x0) * (y1 - y0) > 16_000_000
            or not finite_number(world_width) or world_width <= 0):
        raise ValueError('走廊元数据尺寸无效或超出预算')
    crop = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if crop is None or crop.shape != (y1 - y0, x1 - x0, 3) or crop.size > 16_000_000 * 3:
        raise ValueError('走廊图与元数据尺寸不一致')
    scale = 92.8 / (60. * units)
    base_scale = sw / world_width
    up = scale / base_scale
    if not math.isfinite(up) or up <= 0:
        raise ValueError('走廊缩放比例无效')
    w, h = round(crop.shape[1] * up), round(crop.shape[0] * up)
    if w <= 0 or h <= 0 or w * h > 16_000_000:
        raise ValueError('缩放后的走廊超过像素预算')
    ox = (x0 + .5 / up - sw / 2.) / base_scale
    oy = (sh / 2. - y0 - .5 / up) / base_scale
    corridor = corridor_class(cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA), scale, ox, oy)
    return corridor, dict(scale=scale, ox=ox, oy=oy, resized_width=w, resized_height=h,
                          interpolation='INTER_AREA', pixel_center_affine=True)


def finite_dict(value, depth=0):
    """诊断仅投影有限标量字典，不将数组、帧或任意对象递归输出。"""
    if not isinstance(value, dict) or len(value) > 64 or depth > 3:
        raise ValueError('诊断/统计不是有界字典')
    result = {}
    for key, item in value.items():
        if not isinstance(key, str) or len(key) > 128:
            raise ValueError('诊断键无效')
        if isinstance(item, dict):
            item = finite_dict(item, depth + 1)
        elif item is None or type(item) is bool:
            pass
        elif type(item) in (int, float):
            if not math.isfinite(item):
                raise ValueError('诊断包含非有限数')
        elif isinstance(item, str) and len(item) <= 1024:
            pass
        else:
            raise ValueError('诊断包含非标量对象')
        result[key] = item
    if len(json.dumps(result, ensure_ascii=False)) > 16384:
        raise ValueError('诊断超过16KiB预算')
    return result


def cache_snapshot(model):
    stats = finite_dict(model.cache_stats())
    if type(stats.get('enabled')) is not bool:
        raise ValueError('cache_stats缺少enabled')
    for key in ('budget_bytes', 'bytes', 'peak_bytes', *COUNTERS):
        if key in COUNTERS:
            stats.setdefault(key, 0)
        if type(stats.get(key)) is not int or stats[key] < 0:
            raise ValueError(f'cache_stats计数无效：{key}')
    if not stats['bytes'] <= stats['peak_bytes'] <= stats['budget_bytes'] <= CACHE_BYTES:
        raise ValueError('缓存超出预算或统计不一致')
    return stats


def raw_fix(fix, np):
    # 不用 Fix.to_dict：它会将位置、sigma舍入至两位。
    def scalar(value):
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (tuple, list)):
            return [scalar(v) for v in value]
        if type(value) is float and not math.isfinite(value):
            return {'nonfinite_float': value.hex()}
        if value is None or type(value) in (str, bool, int, float):
            return value
        raise ValueError('Fix出现未支持的非标量字段')
    return {field.name: scalar(getattr(fix, field.name))
            for field in fields(fix) if field.name != 'elapsed'}


def exact_value(value):
    # 浮点hex保留原始数值与负零，比较不经过格式化、round或容差。
    if type(value) is float:
        return {'float_hex': value.hex()}
    if isinstance(value, list):
        return [exact_value(v) for v in value]
    if isinstance(value, dict):
        return {k: exact_value(v) for k, v in value.items()}
    return value


def audited_class(candidate_class, np):
    class AuditedFeatureCache(candidate_class):
        """只包装工具实例；super返回之后验证，不额外触碰候选缓存。"""
        def begin_frame(self, oracle):
            self._audit_oracle = oracle
            self._audit_validation_ns = 0
            self._audit_gathers = []

        def _gather(self, *bounds):
            started = time.perf_counter_ns()
            result = super()._gather(*bounds)
            gather_ns = time.perf_counter_ns() - started
            validation_started = time.perf_counter_ns()
            try:
                oracle = self._audit_oracle
                hash_started = time.perf_counter_ns()
                signature = array_signatures(result, np)
                candidate_hash_ns = time.perf_counter_ns() - hash_started
                # A已prepare全部瓦片，且没有候选缓存；每帧最多一次独立参考gather。
                # 不重复候选gather/locate，不为下一帧预造命中。
                if oracle['reference'] is None:
                    reference_started = time.perf_counter_ns()
                    reference = oracle['model']._gather(*oracle['expected_bounds'])
                    oracle['gather_reference_ms'] = (time.perf_counter_ns() - reference_started) / 1e6
                    hash_started = time.perf_counter_ns()
                    oracle['reference'] = array_signatures(reference, np)
                    oracle['hash_ms'] = (time.perf_counter_ns() - hash_started) / 1e6
                self._audit_gathers.append(dict(bounds=list(bounds), signature=signature,
                    bounds_equal=tuple(bounds) == oracle['expected_bounds'],
                    arrays_equal=signature == oracle['reference'],
                    gather_wall_without_validation_ms=gather_ns / 1e6,
                    candidate_hash_ms=candidate_hash_ns / 1e6))
            finally:
                self._audit_validation_ns += time.perf_counter_ns() - validation_started
            return result
    return AuditedFeatureCache


def array_signatures(pair, np):
    if not isinstance(pair, tuple) or len(pair) != 2:
        raise ValueError('_gather必须返回(points, descriptors)')
    result = {}
    for name, array, width in zip(('points', 'descriptors'), pair, (2, 128)):
        if (not isinstance(array, np.ndarray) or array.dtype.hasobject
                or array.ndim != 2 or array.shape[1] != width):
            raise ValueError('_gather数组合同不符')
        # C序的原始字节，包括浮点位型；不转换dtype、排序或原地修改数组。
        data = memoryview(array).cast('B') if array.flags.c_contiguous and array.size else array.tobytes(order='C')
        result[name] = dict(dtype=array.dtype.str, shape=list(array.shape), nbytes=int(array.nbytes),
                            sha256=hashlib.sha256(data).hexdigest())
    return result


def distribution(values):
    values = sorted(values)
    return dict(n=len(values), mean=sum(values) / len(values) if values else None,
                p50=values[math.ceil(len(values) * .5) - 1] if values else None,
                p95=values[math.ceil(len(values) * .95) - 1] if values else None,
                max=max(values, default=None))


def compare(run, corridor_path, output, cache_bytes, resources):
    from src.perception.lab_io import new_output, write_json
    destination = safe_path(output)
    if destination == ROOT / 'out' or not destination.is_relative_to(ROOT / 'out') or destination.exists():
        raise ValueError('输出必须是本项目out下尚不存在的独占目录')
    meta, units, encoded_corridor, encoded_rois, sources, sampling = read_sources(run, corridor_path)
    destination = new_output(destination)
    # 先落固定样本清单；没有因拒识、耗时或命中情况补样/重排。
    write_json(destination / 'samples.json', dict(source_hashes=sources, **sampling))

    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    if cv2.getNumThreads() != 1:
        raise RuntimeError('OpenCV单线程限制未生效')
    from src.autopilot.geometry import MinimapRoi
    from src.autopilot.localizer import CorridorImage, SiftCorridorLocalizer, QUERY_R_OUT, TILE
    from src.autopilot.aa_feature_cache import FeatureCachedSiftLocalizer
    resources = dict(resources, opencv_threads=cv2.getNumThreads())
    decode_started = time.perf_counter_ns()
    corridor, affine = build_corridor(encoded_corridor, meta, units, cv2, np, CorridorImage)
    corridor_decode_resize_ms = (time.perf_counter_ns() - decode_started) / 1e6
    del encoded_corridor
    audited = audited_class(FeatureCachedSiftLocalizer, np)
    models, cold = {}, {}
    rows, final_cache, cleared_cache, clear_ms = [], {}, {}, {}
    try:
        for name in NAMES:
            started = time.perf_counter_ns()
            model = (SiftCorridorLocalizer(corridor) if name == 'A_sift' else
                     audited(corridor, cache_enabled=name == 'cache_on', cache_bytes=cache_bytes))
            cold[name] = dict(construct_ms=(time.perf_counter_ns() - started) / 1e6,
                              prepare_ms=0., prepare_calls=0, tiles=0)
            models[name] = model
        if type(models['A_sift']) is not SiftCorridorLocalizer:
            raise ValueError('A必须是真正的原SiftCorridorLocalizer实例')
        if len({id(model._tiles) for model in models.values()}) != 3:
            raise ValueError('三个模型必须有独立瓦片索引')
        if any(model.backend != models['A_sift'].backend for model in models.values()):
            raise ValueError('候选改变了原SIFT backend身份')
        pending = set(NAMES)
        while pending:
            for name in NAMES:
                if name not in pending:
                    continue
                started = time.perf_counter_ns()
                done = models[name].prepare(max_tiles=1)
                cold[name]['prepare_ms'] += (time.perf_counter_ns() - started) / 1e6
                cold[name]['prepare_calls'] += 1
                if type(done) is not int or done not in (0, 1):
                    raise ValueError('prepare(max_tiles=1)违反单瓦片合同')
                cold[name]['tiles'] += done
                if done == 0:
                    pending.remove(name)
        h, w = corridor.image.shape[:2]
        tile_count = math.ceil(h / TILE) * math.ceil(w / TILE)
        if any(info['tiles'] != tile_count for info in cold.values()):
            raise ValueError('三个索引未完成同样的全部瓦片prepare')
        for info in cold.values():
            info['total_ms'] = info['construct_ms'] + info['prepare_ms']
        initial_cache = {name: cache_snapshot(models[name]) for name in NAMES[1:]}
        if any(stats['bytes'] for stats in initial_cache.values()):
            raise ValueError('prepare不应预热候选集合缓存')
        processed = 0
        for sample in sampling['samples']:
            row = dict(sample)
            if sample['status'] == 'skipped':
                row['execution_order'] = []
                rows.append(row)
                continue
            pixels = cv2.imdecode(np.frombuffer(encoded_rois[sample['image_index']], dtype=np.uint8),
                                  cv2.IMREAD_COLOR)
            if pixels is None or pixels.shape != (193, 193, 3):
                raise ValueError('回放只接受Recorder原193px BGR ROI')
            roi = MinimapRoi(pixels[13:180, 13:180], (83.5, 83.), sample['scale'])
            prior, stamp = tuple(sample['prior']), sample['captured_at']
            pu, pv = corridor.to_pixel(*prior)
            radius = 60. * corridor.scale + (QUERY_R_OUT + 4.)
            oracle = dict(model=models['A_sift'], expected_bounds=(pu - radius, pv - radius,
                          pu + radius, pv + radius), reference=None,
                          gather_reference_ms=None, hash_ms=0.)
            # 每个有效帧各调用一次，ABC/BCA/CAB轮换；无重测、无最快值挑选。
            rotation = processed % len(NAMES)
            order = NAMES[rotation:] + NAMES[:rotation]
            row.update(status='processed', execution_order=list(order), search_radius_world=60.,
                       roi_shape=[167, 167, 3], roi_center=[83.5, 83.], results={})
            for name in order:
                model = models[name]
                candidate = name != 'A_sift'
                before = cache_snapshot(model) if candidate else None
                if candidate:
                    model.begin_frame(oracle)
                started = time.perf_counter_ns()
                fix = model.locate_roi(roi, stamp, prior=prior, search_radius=60.)
                wall_ms = (time.perf_counter_ns() - started) / 1e6
                validation_ms = model._audit_validation_ns / 1e6 if candidate else 0.
                raw = raw_fix(fix, np)
                result = dict(fix_raw=raw, fix_exact=exact_value(raw),
                              fix_elapsed_raw_ms=float(fix.elapsed) * 1000.,
                              locate_wall_raw_ms=wall_ms, validation_overhead_ms=validation_ms,
                              compute_without_validation_ms=wall_ms - validation_ms)
                if candidate:
                    after = cache_snapshot(model)
                    diagnostics = finite_dict(model.last_diagnostics)
                    gathers = model._audit_gathers
                    gather_ms = diagnostics.get('gather_ms')
                    if not finite_number(gather_ms) or gather_ms < 0:
                        raise ValueError('候选缺少有效gather_ms')
                    result.update(diagnostics=diagnostics, gather_ms=gather_ms,
                        gather_timing_source='candidate_diagnostics_before_outer_validation',
                        gather_wall_without_validation_ms=sum(g['gather_wall_without_validation_ms'] for g in gathers),
                        gather_calls=len(gathers), gather_checks=gathers,
                        candidate_hash_ms=sum(g['candidate_hash_ms'] for g in gathers),
                        cache=dict(before=before, after=after,
                            counter_delta={key: after[key] - before[key] for key in COUNTERS}))
                else:
                    result.update(gather_ms=None, gather_timing_source='independent_prepared_reference_only',
                                  gather_in_locate_ms=None, cache=None)
                row['results'][name] = result
            reference = row['results']['A_sift']
            reference['gather_ms'] = oracle['gather_reference_ms']
            reference['gather_reference_hash_ms'] = oracle['hash_ms']
            reference['gather_reference_signature'] = oracle['reference']
            checks = {}
            for name in NAMES[1:]:
                result = row['results'][name]
                all_fields = set(reference['fix_exact']) | set(result['fix_exact'])
                different = sorted(key for key in all_fields
                                   if key not in reference['fix_exact'] or key not in result['fix_exact']
                                   or reference['fix_exact'][key] != result['fix_exact'][key])
                gathers = result['gather_checks']
                checks[name] = dict(fix_exact_equal=not different, fix_different_fields=different,
                    gather_exact_equal=all(g['arrays_equal'] and g['bounds_equal'] for g in gathers)
                        if gathers else None,
                    gather_status='checked' if gathers else 'not_requested', gather_calls=len(gathers))
            row['comparison'] = checks
            # 原算法有效ROI仅few_query_keypoints在gather之前返回；不插桩A也核对调用覆盖。
            expected_gathers = 0 if reference['fix_raw']['reason'] == 'few_query_keypoints' else 1
            row['original_expected_gather_calls'] = expected_gathers
            # 原算法每帧至多一次gather；缺少请求时明确标识，不造出空数组证明。
            row['gather_request_counts_equal'] = (
                checks['cache_off']['gather_calls'] == checks['cache_on']['gather_calls'] == expected_gathers)
            rows.append(row)
            processed += 1
        final_cache = {name: cache_snapshot(models[name]) for name in NAMES[1:]}
    finally:
        # 只在整轮结束/异常退出后清理；帧间不清、不重新预热缓存。
        for name in NAMES[1:]:
            if name in models:
                started = time.perf_counter_ns()
                models[name].clear_cache()
                clear_ms[name] = (time.perf_counter_ns() - started) / 1e6
                cleared_cache[name] = cache_snapshot(models[name])
                if cleared_cache[name]['bytes'] != 0:
                    raise ValueError('clear_cache没有释放候选缓存')

    complete = [row for row in rows if row['status'] == 'processed']
    failures = [dict(image_index=row['image_index'], comparison=row['comparison'],
                     gather_request_counts_equal=row['gather_request_counts_equal'])
                for row in complete if not row['gather_request_counts_equal']
                or any(not check['fix_exact_equal'] or check['gather_exact_equal'] is False
                       for check in row['comparison'].values())]
    gather_frames = sum(row['comparison']['cache_on']['gather_calls'] > 0 for row in complete)
    status = 'mismatch' if failures else ('matched_on_observed_samples' if complete and gather_frames else 'insufficient_samples')
    modules = {}
    for name in NAMES:
        results = [row['results'][name] for row in complete]
        modules[name] = dict(samples=len(results),
            accepted=sum(result['fix_raw']['accepted'] for result in results),
            reasons=dict(Counter(result['fix_raw']['reason'] or 'accepted' for result in results)),
            compute_without_validation_ms=distribution([r['compute_without_validation_ms'] for r in results]),
            locate_wall_raw_ms=distribution([r['locate_wall_raw_ms'] for r in results]),
            validation_overhead_ms=distribution([r['validation_overhead_ms'] for r in results]),
            gather_ms=distribution([r['gather_ms'] for r in results if r['gather_ms'] is not None]),
            gather_timing_source=('independent_prepared_reference_only' if name == 'A_sift'
                                  else 'candidate_diagnostics_before_outer_validation'))
        if name != 'A_sift':
            modules[name].update(cache_before=initial_cache[name], cache_after=final_cache[name],
                cache_after_clear=cleared_cache[name], clear_cache_ms=clear_ms[name],
                hit_frames=sum(r['diagnostics'].get('cache_hit') is True for r in results),
                gather_not_requested_frames=sum(r['gather_calls'] == 0 for r in results))
    paired = {}
    for left, right in (('A_sift', 'cache_off'), ('cache_off', 'cache_on'), ('A_sift', 'cache_on')):
        deltas = [row['results'][right]['compute_without_validation_ms']
                  - row['results'][left]['compute_without_validation_ms'] for row in complete]
        paired[f'{right}_minus_{left}_ms'] = distribution(deltas)
    code_hashes = {}
    for relative in ('tools/compare_feature_cache.py', 'tools/replay_localization_modules.py',
                     'tools/offline_resources.py', 'src/autopilot/localizer.py',
                     'src/autopilot/aa_feature_cache.py', 'src/autopilot/geometry.py'):
        code_hashes[relative] = sha256(bounded_bytes(ROOT / relative, MIB))
    summary = dict(schema=1, status=status, accuracy='unknown', live=False, ground_truth=False,
        no_game_io=True, production_enabled=False, source_hashes=sources, code_sha256=code_hashes,
        resources=resources, versions=dict(python=sys.version.split()[0], opencv=cv2.__version__, numpy=np.__version__),
        sampling_policy=sampling['policy'], selected=len(rows), processed=len(complete),
        skipped=[dict(image_index=r['image_index'], file=r['file'], reason=r['reason'])
                 for r in rows if r['status'] == 'skipped'],
        gather_checked_frames=gather_frames, gather_not_requested_frames=len(complete) - gather_frames,
        mismatch_frames=failures, affine=affine, units_per_meter=units, search_radius_world=60.,
        cache_budget_bytes=cache_bytes, corridor_decode_resize_ms=corridor_decode_resize_ms,
        cold_costs=cold, modules=modules, paired_same_sample_deltas=paired,
        timing_contract=dict(
            runs_per_model_per_frame=1, order='ABC/BCA/CAB per processed frame',
            corrected_total='locate_wall_raw_ms minus validation_overhead_ms; no clamping or rounding',
            validation='candidate hash + at most one original prepared gather/hash per frame + comparisons/bookkeeping',
            candidate_gather='internal diagnostics and outer super-call wall both exclude validation already',
            original_gather='separate prepared reference only; original locate is not instrumented',
            fix_elapsed='raw Fix.elapsed includes candidate validation; never use it as corrected compute time'),
        limits=['saved lossy Recorder ROI; not exact production frame',
                'shared preceding recorded estimate is not independent ground truth',
                'age gate is captured_at minus tick.t; source-frame age is separately reported',
                'single bounded run; no fastest-of-repeats selection',
                'hash overhead is deducted, but validation may affect CPU caches and allocation state',
                'original reference gather is validation-only, not a decomposition of original locate time',
                'offline compute comparison is not end-to-end latency, live benefit or accuracy evidence'])
    write_json(destination / 'rows.json', rows)
    write_json(destination / 'comparison.json', summary)
    artifacts = {name: sha256(bounded_bytes(destination / name, 16 * MIB))
                 for name in ('samples.json', 'rows.json', 'comparison.json')}
    write_json(destination / 'sha256.json', dict(algorithm='sha256', files=artifacts,
                                               note='清单本身不作自哈希；输入与源码哈希见comparison.json'))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='已有felis/202运行目录，包含summary.json/autopilot')
    parser.add_argument('--corridor', type=Path, required=True, help='已有202走廊图，旁边须有同名.json元数据')
    parser.add_argument('--output', type=Path, required=True, help='本项目out下尚不存在的新目录')
    parser.add_argument('--cache-bytes', type=int, default=CACHE_BYTES, help='候选缓存预算，默认8MiB且不得超过8MiB')
    args = parser.parse_args()
    if not 0 <= args.cache_bytes <= CACHE_BYTES:
        parser.error('--cache-bytes必须在0至8388608之间')
    try:
        resources = resource_limits()
        print(json.dumps({'resource_limits': resources}, ensure_ascii=False), flush=True)
        summary = compare(args.run, args.corridor, args.output, args.cache_bytes, resources)
        print(json.dumps(dict(output=str(Path(args.output).resolve()), status=summary['status'],
                              selected=summary['selected'], processed=summary['processed'],
                              accuracy='unknown', live=False, ground_truth=False), ensure_ascii=False), flush=True)
        return 1 if summary['status'] == 'mismatch' else (0 if summary['processed'] and summary['gather_checked_frames'] else 2)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError, OverflowError) as exc:
        print(f'离线对照未完成：{type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
