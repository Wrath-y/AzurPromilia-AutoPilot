"""按本地模型逐设备离线基准；不测游戏、不把缺失GPU数据填零。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--backend', choices=('openvino', 'ort_cuda', 'ort_directml'), default='openvino')
    p.add_argument('--devices', nargs='+', default=['CPU'])
    p.add_argument('--allow-cpu-fallback', action='store_true')
    p.add_argument('--max-samples', type=int, default=32)
    p.add_argument('--repeats', type=int, default=2)
    a = p.parse_args(argv)
    if not 1 <= a.max_samples <= 128 or not 1 <= a.repeats <= 10 or len(a.devices) > 4:
        raise ValueError('基准预算超限')
    import cv2
    import psutil
    cv2.setNumThreads(1)
    from src.inference.adapters.openvino import OpenVINOModel
    from src.inference.contracts import FrameContext
    from src.inference.manifest import load_manifest
    from src.perception.dataset import read_dataset, load_sample
    from src.perception.evaluation import latency_summary
    from src.perception.lab_io import new_output, sha256, write_json
    from src.perception.preprocess import prepare_patch
    output = new_output(a.output)
    dataset = read_dataset(a.dataset)
    manifest = load_manifest(a.model)
    preprocessing = prepare_patch
    if manifest.document['provenance'].get('foreground_mask') is not None:
        from src.perception.preprocess import ModelPreprocessor
        preprocessing = ModelPreprocessor(manifest)
    samples = dataset['samples'][:a.max_samples]
    process = psutil.Process()
    runs = []
    for device in a.devices:
        if a.backend == 'openvino':
            session = OpenVINOModel(a.model, device=device, allow_cpu_fallback=a.allow_cpu_fallback)
        else:
            from src.inference.factory import create_model
            session = create_model(a.model, backend=a.backend, device=device, allow_cpu_fallback=a.allow_cpu_fallback)
        memory_before = process.memory_info().rss
        peak_rss = memory_before
        rows = []
        try:
            ready = session.initialize()
            peak_rss = max(peak_rss, process.memory_info().rss)
            if ready:
                for repeat in range(a.repeats):
                    for sample in samples:
                        loading = time.perf_counter()
                        image = load_sample(a.dataset, sample)
                        started = time.perf_counter()
                        tensor, transform, _ = preprocessing(image)
                        after_preprocess = time.perf_counter()
                        source = sample['source']
                        result = session.infer(tensor, FrameContext(str(source['frame_id']),
                            captured_at=source.get('captured_at'), clock_domain=source['clock_domain'],
                            original_size=tuple(source['size'])))
                        finished = time.perf_counter()
                        peak_rss = max(peak_rss, process.memory_info().rss)
                        rows.append(dict(sample_id=sample['id'], repeat=repeat,
                            status=result.status, result=result.to_dict(),
                            file_read_ms=(started-loading)*1000,
                            preprocess_ms=(after_preprocess-started)*1000,
                            pipeline_ms=(finished-started)*1000))
            succeeded = sum(row['status'] == 'ok' for row in rows)
            failed = len(rows)-succeeded
            runs.append(dict(requested_device=device, initialized=ready,
                             complete=bool(ready and succeeded and not failed),
                             succeeded=succeeded, failed=failed, model_status=session.status,
                             rows=rows, warm_latency=latency_summary([row['pipeline_ms'] for row in rows if row['status'] == 'ok']),
                             failure_latency=latency_summary([row['pipeline_ms'] for row in rows if row['status'] != 'ok']),
                             rss_before=memory_before, peak_observed_rss=peak_rss,
                             memory_scope='本进程阶段采样RSS，非设备内存或全时刻峰值',
                             gpu_memory_bytes=None, game_fps_impact=None, accuracy=None))
        finally:
            session.close()
    dataset_file = a.dataset/'manifest.json' if a.dataset.is_dir() else a.dataset
    report = dict(schema=1, model_manifest_sha256=manifest.digest,
                  dataset_sha256=sha256(dataset_file), sample_selection='清单顺序的有界前缀，仅性能探针',
                  selected_ids=[s['id'] for s in samples], runs=runs,
                  production_enabled=False, independent_accuracy_measured=False,
                  no_game_io=True, notes=['缺少CUDA/DirectML运行时不自动安装。',
                    'OpenVINO GPU指其可用设备插件，不等同NVIDIA CUDA。',
                    'CPU单线程基准不代表所有低配置机器；异构设备必须单独验证。'])
    write_json(output/'benchmark.json', report)
    print(json.dumps(dict(output=str(output), devices=[dict(device=r['requested_device'],
                          initialized=r['initialized'], warm=r['warm_latency']) for r in runs]),ensure_ascii=False))
    return 0 if all(r['complete'] for r in runs) else 2


if __name__ == '__main__':
    raise SystemExit(main())
