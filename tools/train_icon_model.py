"""轻量图标模型离线训练/导出；默认拒绝缺少独立审核分组的数据。

示例：python -B tools/train_icon_model.py --dataset dataset/manifest.json --output NEW
演练：python -B tools/train_icon_model.py --synthetic-smoke --output NEW
不连接游戏、不改当前模型；合成演练不构成识别质量证明。
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def synthetic_data(seed=0, count=96):
    """独立生成颜色/形状任务，仅检验梯度、序列化及CPU推理链。"""
    import cv2
    import numpy as np
    from src.perception.preprocess import prepare_patch
    rng = np.random.default_rng(seed)
    classes = ['synthetic_shell_mark', 'synthetic_gold_disc', 'synthetic_cross']
    images, labels = [], []
    for index in range(count):
        label = index % len(classes)
        image = rng.integers(5, 75, (32, 32, 3), dtype=np.uint8)
        cx, cy = int(rng.integers(13, 19)), int(rng.integers(13, 19))
        if label == 0:
            cv2.ellipse(image, (cx, cy), (8, 11), 0, 0, 360, (225, 225, 225), -1)
            cv2.rectangle(image, (cx-3, cy-2), (cx+3, cy+5), (60, 155, 205), -1)
        elif label == 1:
            cv2.circle(image, (cx, cy), 9, (30, 180, 240), -1)
        else:
            cv2.rectangle(image, (cx-2, cy-10), (cx+2, cy+10), (240, 240, 240), -1)
            cv2.rectangle(image, (cx-10, cy-2), (cx+10, cy+2), (240, 240, 240), -1)
        images.append(prepare_patch(image)[0][0])
        labels.append(label)
    return np.stack(images), np.asarray(labels, dtype=np.int64), classes


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--dataset', type=Path)
    source.add_argument('--synthetic-smoke', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--foreground-mask', type=Path, help='已审核前景二值掩膜；例如保留白壳和金纹，排除地形')
    p.add_argument('--development-only', action='store_true', help='仅开发候选；仍须已审核且至少两个类别')
    p.add_argument('--architecture', choices=('tinyconv', 'linear'), default='tinyconv')
    p.add_argument('--jitter-px', type=int, default=0, help='训练候选的平移增强半径0～4；原批次/来源组保持不变')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--seed', type=int, default=19)
    p.add_argument('--max-seconds', type=float, default=60.)
    p.add_argument('--max-samples', type=int, default=512)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    from src.perception.evaluation import classification_metrics, dataset_readiness, reviewed_class
    from src.perception.lab_io import export_model, new_output, save_weights, sha256, write_json
    from src.perception.preprocess import prepare_patch
    from src.perception.tiny_model import ARCHITECTURE, LINEAR_ARCHITECTURE, probabilities, train_classifier
    if not 2 <= args.max_samples <= 2048 or not 0 <= args.jitter_px <= 4:
        raise ValueError('max-samples须在2～2048、jitter-px须在0～4之间')
    output = new_output(args.output)
    foreground_mask = None
    if args.foreground_mask is not None:
        raw = args.foreground_mask.read_bytes()
        if len(raw) > 1024*1024:
            raise ValueError('前景掩膜超过1MiB')
        foreground_mask = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if (foreground_mask is None or foreground_mask.ndim != 2 or foreground_mask.dtype != np.uint8
                or max(foreground_mask.shape) > 128 or not foreground_mask.any()
                or not np.isin(foreground_mask, (0, 255)).all()):
            raise ValueError('需要已审核、尺寸不超过128px的二值前景掩膜')
        if args.synthetic_smoke:
            raise ValueError('合成流程演练不接外部真实前景掩膜')
    if args.synthetic_smoke:
        images, labels, classes = synthetic_data(args.seed, min(96, args.max_samples))
        provenance = dict(kind='synthetic_smoke', implementation='independent_numpy_tinyconv',
                          dataset_license='generated_shapes_only', code_origin='independently_implemented',
                          seed=args.seed, does_not_establish_game_accuracy=True)
        readiness = dict(ready_for_independent_evaluation=False, gaps=['仅合成流程演练，无游戏准确率结论'])
        evaluation_status = 'unvalidated'
        chosen = []
    else:
        from src.perception.dataset import read_dataset, load_sample
        document = read_dataset(args.dataset, verify=True)
        readiness = dataset_readiness(document)
        write_json(output/'dataset-readiness.json', readiness)
        if not readiness['ready_for_independent_evaluation'] and not args.development_only:
            write_json(output/'result.json', dict(status='blocked_insufficient_reviewed_groups',
                       readiness=readiness, production_enabled=False))
            print(json.dumps(dict(output=str(output), status='blocked_insufficient_reviewed_groups'), ensure_ascii=False))
            return 2
        classes = [entry['id'] if isinstance(entry, dict) else entry for entry in document['classes']]
        chosen = [sample for sample in document['samples']
                  if sample['split'] == 'train' and reviewed_class(sample) in classes]
        if not chosen or len(chosen) > args.max_samples:
            raise ValueError('训练样本为空或超过显式预算；不会静默采样或改变分组')
        labels = np.asarray([classes.index(reviewed_class(sample)) for sample in chosen], dtype=np.int64)
        if set(labels.tolist()) != set(range(len(classes))):
            raise ValueError('每个声明类别都须有已审核训练样本；缺失类别不能训练')
        patches, expanded_labels = [], []
        jitter = args.jitter_px
        offsets = [(0, 0)] if not jitter else [(0, 0),(-jitter,0),(jitter,0),(0,-jitter),(0,jitter),
                                             (-jitter,-jitter),(jitter,jitter)]
        if len(chosen)*len(offsets) > args.max_samples:
            raise ValueError('增强后样本数超预算；请显式调整max-samples')
        for sample, label in zip(chosen, labels):
            image = load_sample(args.dataset, sample)
            mask = foreground_mask
            if mask is not None and mask.shape != image.shape[:2]:
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            # 增强只移动已审核前景，背景为0；不复制候选外的未知地形。
            foreground = image.copy()
            if mask is not None:
                foreground[mask == 0] = 0
            for dx, dy in offsets:
                shifted = cv2.warpAffine(foreground, np.float32([[1,0,dx],[0,1,dy]]),
                                        (image.shape[1],image.shape[0]), flags=cv2.INTER_NEAREST,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                patches.append(prepare_patch(shifted, mask=mask)[0][0])
                expanded_labels.append(int(label))
        images = np.stack(patches)
        labels = np.asarray(expanded_labels, dtype=np.int64)
        dataset_path = args.dataset/'manifest.json' if args.dataset.is_dir() else args.dataset
        provenance = dict(kind='reviewed_dataset', dataset_sha256=sha256(dataset_path),
                          dataset_id=document['dataset_id'], training_groups=sorted({s['group_id'] for s in chosen}),
                          sample_ids=[s['id'] for s in chosen], code_origin='independently_implemented',
                          augmentation=dict(kind='reviewed_foreground_translation', offsets=offsets,
                                            training_only=True, inherits_original_groups=True),
                          labels_from='reviewed_or_user_confirmed_visible_only', data_license='not_evaluated_for_distribution')
        evaluation_status = 'development'
    architecture = ARCHITECTURE if args.architecture == 'tinyconv' else LINEAR_ARCHITECTURE
    started = time.perf_counter()
    model, training = train_classifier(images, labels, classes=len(classes), architecture=architecture,
                                      seed=args.seed, epochs=args.epochs, max_seconds=args.max_seconds)
    save_weights(output, model)
    prediction = probabilities(model.forward(images)).argmax(axis=1)
    metrics = classification_metrics([dict(true_label=classes[int(truth)], predicted_label=classes[int(pred)])
                                      for truth, pred in zip(labels, prediction)], classes)
    metrics['scope'] = '训练样本拟合诊断，不是独立测试准确率'
    manifest = export_model(output, model, classes, model_id='icon-'+args.architecture+'-candidate',
                            provenance=provenance, foreground_mask=foreground_mask,
                            evaluation=dict(status=evaluation_status,
                            production_approved=False, independent_holdout_measured=False,
                            dataset_readiness=readiness))
    # 数值一致性检查不是识别质量；同一权重的NumPy和OpenVINO输出应相符。
    import openvino as ov
    compiled = ov.Core().compile_model(str(output/'model.xml'), 'CPU', {
        'INFERENCE_NUM_THREADS': 1, 'NUM_STREAMS': '1', 'PERFORMANCE_HINT': 'LATENCY',
        'INFERENCE_PRECISION_HINT': 'f32'})
    test_input = images[:1]
    expected = model.forward(test_input)
    observed = np.asarray(compiled({'image': test_input})[compiled.output(0)])
    error = float(np.max(np.abs(expected-observed)))
    if not np.allclose(expected, observed, rtol=2e-4, atol=2e-4):
        raise ValueError(f'NumPy/OpenVINO导出不一致：max_abs_error={error}')
    result = dict(status='synthetic_smoke_complete' if args.synthetic_smoke else 'development_model_exported',
                  manifest=manifest.name, training=training, training_diagnostic=metrics,
                  export_parity=dict(max_abs_error=error, verified=True),
                  elapsed_seconds=time.perf_counter()-started, independent_test_accuracy=None,
                  production_enabled=False, dataset_readiness=readiness,
                  requested_backend='openvino_cpu', execution_devices=[str(v) for v in compiled.get_property('EXECUTION_DEVICES')])
    write_json(output/'result.json', result)
    print(json.dumps(dict(output=str(output), status=result['status'], parameters=model.parameter_count,
                         weights_bytes=training['weights_bytes'], export_max_abs_error=error), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
