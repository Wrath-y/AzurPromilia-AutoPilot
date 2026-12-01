"""离线图标分类回放；只读审核数据与本地manifest，输出新实验目录。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run_replay(dataset_path, model_path, output, *, device='CPU', allow_cpu_fallback=False,
               split='test', threshold=.8, margin=.1, max_samples=512, model_factory=None, backend='openvino'):
    import cv2
    cv2.setNumThreads(1)
    from src.inference.adapters.openvino import OpenVINOModel
    from src.inference.contracts import FrameContext
    from src.inference.manifest import load_manifest
    from src.perception.dataset import read_dataset, load_sample
    from src.perception.evaluation import classification_metrics, dataset_readiness, reviewed_class, latency_summary
    from src.perception.lab_io import new_output, sha256, write_json
    from src.perception.preprocess import prepare_patch
    if not 0 <= threshold <= 1 or not 0 <= margin <= 1 or not 1 <= max_samples <= 5000:
        raise ValueError('阈值、margin或样本上限无效')
    manifest = load_manifest(model_path)
    preprocessing = prepare_patch
    if manifest.document['provenance'].get('foreground_mask') is not None:
        from src.perception.preprocess import ModelPreprocessor
        preprocessing = ModelPreprocessor(manifest)
    document = read_dataset(dataset_path, verify=True)
    declared_classes = {entry['id'] if isinstance(entry, dict) else entry for entry in document['classes']}
    if declared_classes != set(manifest.document['classes']):
        raise ValueError('模型与数据集类别集合不一致；须先显式定义类别映射，不能丢弃未知真值')
    dataset_file = Path(dataset_path)
    if dataset_file.is_dir():
        dataset_file /= 'manifest.json'
    selected = [sample for sample in document['samples'] if split == 'all' or sample['split'] == split]
    if len(selected) > max_samples:
        raise ValueError('样本超过显式预算，不静默抽样')
    output = new_output(output)
    if model_factory is not None or backend == 'openvino':
        model = (model_factory or OpenVINOModel)(model_path, device=device, allow_cpu_fallback=allow_cpu_fallback)
    else:
        from src.inference.factory import create_model
        model = create_model(model_path, backend=backend, device=device, allow_cpu_fallback=allow_cpu_fallback)
    rows = []
    seen = set()
    started = time.perf_counter()
    try:
        initialized = model.initialize()
        if initialized:
            for sample in selected:
                source = sample['source']
                identity = (source['sha256'], source.get('session_id'), tuple(sample['roi']))
                if identity in seen:
                    rows.append(dict(sample_id=sample['id'], status='duplicate_sample', group_id=sample['group_id'],
                                     true_label=None, predicted_label=None))
                    continue
                seen.add(identity)
                begin = time.perf_counter()
                image = load_sample(dataset_path, sample)
                loaded = time.perf_counter()
                tensor, transform, _ = preprocessing(image)
                prepared = time.perf_counter()
                context = FrameContext(frame_id=str(source['frame_id']),
                    captured_at=source.get('captured_at'), clock_domain=source['clock_domain'],
                    sequence=source.get('sequence'), run_id=source.get('run_id'), route_id=source.get('route_id'),
                    original_size=tuple(source['size']))
                result = model.infer(tensor, context)
                row = result.to_dict()
                payload = result.payload or {}
                scores = payload.get('scores', [])
                ranked = sorted(scores, reverse=True)
                prediction = payload.get('classification', {}).get('label')
                accepted = bool(result.status == 'ok' and len(ranked) >= 2
                                and ranked[0] >= threshold and ranked[0]-ranked[1] >= margin)
                row.update(sample_id=sample['id'], group_id=sample['group_id'], split=sample['split'],
                           true_label=reviewed_class(sample), predicted_label=prediction if accepted else None,
                           accepted=accepted, score_type='softmax_uncalibrated', roi=sample['roi'],
                           transform=transform, label_status=sample['label']['status'],
                           visibility=sample['label']['visibility'],
                           image_load_ms=(loaded-begin)*1000, preprocess_ms=(prepared-loaded)*1000,
                           pipeline_ms=(time.perf_counter()-loaded)*1000,
                           original_source=source, historical_frame_age_ms=None)
                rows.append(row)
        readiness = dataset_readiness(document)
        training_groups = set(manifest.document['provenance'].get('training_groups', []))
        evaluation_groups = {sample['group_id'] for sample in selected}
        overlap = sorted(training_groups & evaluation_groups)
        dataset_digest = sha256(dataset_file)
        same_dataset = manifest.document['provenance'].get('dataset_sha256') == dataset_digest
        independent = bool(split == 'test' and readiness['ready_for_independent_evaluation']
                           and training_groups and not overlap and same_dataset
                           and manifest.document['provenance'].get('kind') != 'synthetic_smoke')
        quality = classification_metrics(rows, manifest.document['classes'])
        succeeded = sum(row['status'] == 'ok' for row in rows)
        failed = sum(row['status'] not in ('ok', 'duplicate_sample') for row in rows)
        status = ('model_unavailable' if not initialized else 'empty_selection' if not rows
                  else 'inference_failed' if failed or not succeeded else 'complete')
        report = dict(schema=1, status=status,
                      dataset_sha256=dataset_digest, model_manifest_sha256=manifest.digest,
                      model_status=model.status, split=split, requested_samples=len(selected),
                      rows=rows, quality=quality, succeeded=succeeded, failed=failed,
                      latency=latency_summary([row['pipeline_ms'] for row in rows if row['status'] == 'ok']),
                      failure_latency=latency_summary([row['pipeline_ms'] for row in rows
                                                      if row['status'] not in ('ok', 'duplicate_sample')]),
                      elapsed_seconds=time.perf_counter()-started,
                      independent_evaluation=independent, same_training_dataset=same_dataset,
                      overlapping_training_groups=overlap,
                      scope='独立测试' if independent else '开发/同源/未审核回放，不作泛化准确率',
                      threshold=dict(min_score=threshold, min_margin=margin, calibrated=False),
                      dataset_readiness=readiness, production_enabled=False,
                      detection_recall=None, game_fps_impact=None, gpu_memory_bytes=None)
        write_json(output/'replay.json', report)
        return report
    finally:
        model.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--backend', choices=('openvino', 'ort_cuda', 'ort_directml'), default='openvino')
    p.add_argument('--device', default='CPU')
    p.add_argument('--allow-cpu-fallback', action='store_true')
    p.add_argument('--split', choices=('train', 'validation', 'test', 'unassigned', 'all'), default='test')
    p.add_argument('--threshold', type=float, default=.8)
    p.add_argument('--margin', type=float, default=.1)
    p.add_argument('--max-samples', type=int, default=512)
    a = p.parse_args(argv)
    report = run_replay(a.dataset, a.model, a.output, device=a.device, allow_cpu_fallback=a.allow_cpu_fallback,
                        split=a.split, threshold=a.threshold, margin=a.margin,
                        max_samples=a.max_samples, backend=a.backend)
    print(json.dumps(dict(output=str(a.output), status=report['status'], samples=report['requested_samples'],
                         independent_evaluation=report['independent_evaluation']), ensure_ascii=False))
    return 0 if report['status'] == 'complete' else 2


if __name__ == '__main__':
    raise SystemExit(main())
