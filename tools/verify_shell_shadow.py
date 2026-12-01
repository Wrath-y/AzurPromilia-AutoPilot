"""隔离安装开发白壳模板并回放真实影子消费者；不访问游戏、不修改用户数据目录。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def bounded(path, limit):
    path = Path(path).absolute()
    for part in (path, *path.parents):
        if part.is_symlink() or getattr(part, 'is_junction', lambda: False)():
            raise ValueError('回放输入不接受链接')
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError('回放输入缺失或超出预算')
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError('回放输入超过预算')
    return data


class ReplayClock:
    """保留源帧perf_counter值；处理期间真实耗时推进，切帧只在worker空闲时进行。"""
    def set_frame(self, stamp):
        self.source, self.started = stamp, time.perf_counter()

    def perf_counter(self):
        return self.source + .01 + time.perf_counter() - self.started


def verify(manifest, samples, output, variant='local'):
    import cv2
    import numpy as np
    from src import experiment_registry as registry
    from src.autopilot import SCHEME_AA, SCHEME_CONFIG_KEY
    from src.autopilot.aa_shadow import AAShadowWorker
    from src.inference.contracts import FrameContext
    from src.map.wasd_navigation import Context
    from src.perception.icons.install import install_shell_template
    from src.perception.icons.baseline import load_template
    from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
    from skibo.server.api import Api

    cv2.setNumThreads(1)
    output = Path(output).absolute()
    if output.exists() or not output.resolve().is_relative_to(ROOT / 'out'):
        raise ValueError('结果必须使用项目out下新目录')
    for part in (output, *output.parents):
        if part.is_symlink() or getattr(part, 'is_junction', lambda: False)():
            raise ValueError('输出不支持链接')
    source_manifest = bounded(manifest, registry.SHELL_MANIFEST_MAX_BYTES)
    sample_bytes = bounded(Path(samples) / 'summary.json', 2 * 1024 * 1024)
    source = json.loads(sample_bytes)
    if (source.get('capture_clock') != 'perf_counter' or source.get('frame_size') != [1920, 1080]
            or len(source.get('frames', [])) < 21):
        raise ValueError('需要既有1080p、至少21帧的原始perf_counter采样')
    spec = load_template(manifest)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(scope='isolated install and real shadow consumer; not accuracy or live acceptance',
        no_game_io=True, user_data_unchanged=True, calibration=None,
        source_manifest_sha256=hashlib.sha256(source_manifest).hexdigest(),
        sample_manifest_sha256=hashlib.sha256(sample_bytes).hexdigest(),
        template_id=spec.template_id, rows=[], visibility_basis='explicit offline world-screen assumption',
        limitations=['single existing encounter, no independent holdout',
                     'screen recognizer and input controller are not run',
                     'original source times retained; replay clock maps real computation elapsed',
                     'candidate scores are not probabilities or confirmed detections'])
    with TemporaryDirectory(prefix='skibo-shell-verification-') as directory:
        root = Path(directory)
        api = Api(SimpleNamespace(simulate=True), root, readonly=True)
        report['missing_before_install'] = not api._shell_resource_status()[0]
        installed = install_shell_template(manifest, root)
        report['installed'] = {key: value for key, value in installed.items()
                               if key not in ('path', 'manifest', 'directory', 'data_root')}
        available, reason = api._shell_resource_status()
        report['metadata_after_install'] = dict(available=available, reason=reason)
        if not available:
            raise ValueError('安装后API仍不可用')
        target = root / registry.SHELL_TEMPLATE_RELATIVE
        if target.read_bytes() != source_manifest:
            raise ValueError('安装修改了原清单')
        task = SpecialKiboScanTask.__new__(SpecialKiboScanTask)
        task.config = {**registry.DEFAULTS, SCHEME_CONFIG_KEY: SCHEME_AA, registry.SHELL_KEY: variant}
        task.data_root = root
        task._prepare_experiment_resources()
        report['task_preflight_passed'] = True
        clock = ReplayClock()
        context = Context('felis', 'north_up', 'offline', 'shell-replay')
        owner = AAShadowWorker(None, {'shell_shadow': variant}, data_root=root,
                               epoch=1, clock=clock)
        try:
            # 间隔5帧保持原时间和总1Hz门；首帧只冷加载，不重复提交同帧。
            for index in (0, 5, 10, 15, 20):
                entry = source['frames'][index]
                relative = Path(entry['full_frame'])
                if relative.is_absolute() or '..' in relative.parts or relative.drive:
                    raise ValueError('源帧路径越界')
                path = Path(samples) / relative
                data = bounded(path, 16 * 1024 * 1024)
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.shape != (1080, 1920, 3):
                    raise ValueError('必须使用原始1080p完整帧，不补黑或缩放')
                stamp = entry['capture_timestamp']
                frame = FrameContext(f'shell:{index}', stamp, sequence=entry['sequence'],
                    run_id='isolated-shell-replay', route_id='offline', original_size=(1920, 1080))
                clock.set_frame(stamp)
                submitted = owner.submit(image, captured_at=stamp, frame_context=frame,
                    context=context, epoch=1, visible_world=True)
                if not submitted:
                    raise ValueError('既定源帧未能通过影子准入')
                deadline = time.monotonic() + 2.
                while not owner._worker.idle and time.monotonic() < deadline:
                    time.sleep(.005)
                if not owner._worker.idle:
                    raise RuntimeError('真实影子worker未在有界等待内完成')
                snapshot = owner.poll(frame_context=frame, context=context, epoch=1)
                if not snapshot or not snapshot['samples']:
                    raise ValueError('影子未领取样本')
                sample = snapshot['samples'][-1]
                if sample['context']['frame']['frame_id'] != frame.frame_id:
                    raise ValueError('影子样本来源错配')
                report['rows'].append(dict(index=index, source_sha256=hashlib.sha256(data).hexdigest(),
                    sample=sample))
                print(json.dumps({'index': index, 'status': sample['status'], 'reason': sample['reason'],
                    'proposals': sample['rawresult'].get('proposal_count'),
                    'computation_ms': sample['time']['computation_ms']}, ensure_ascii=False), flush=True)
            report['worker_counts'] = snapshot['counts']
        finally:
            report['closed'] = owner.close(timeout=2.)
        if not report['closed']:
            raise RuntimeError('影子worker关闭未确认')
        # 仍只操作本次临时目录：哈希破坏应被真实任务预检阻止。
        metadata = json.loads(source_manifest)
        asset = target.parent / metadata['assets']['template']['path']
        with asset.open('ab') as stream:
            stream.write(b'corrupt-test')
        try:
            task._prepare_experiment_resources()
        except Exception as exc:
            from src.map.wasd_navigation import NavigationError
            if not isinstance(exc, NavigationError):
                raise
            report['tamper_preflight_rejected'] = True
        else:
            raise ValueError('篡改素材未被启动预检拒绝')
    statuses = [row['sample']['status'] for row in report['rows']]
    report['variant'] = variant
    report['ok'] = (report['missing_before_install'] and report['closed']
        and report['tamper_preflight_rejected']
        and statuses[0] == ('warming' if variant == 'local' else 'candidate')
        and all(status in ('candidate', 'diagnostic') for status in statuses[1:]))
    (output / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report['ok']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--samples', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variant', choices=('local', 'local_same_frame'), default='local')
    args = parser.parse_args()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM'):
        os.environ[name] = '1'
    os.environ['OPENCV_IO_MAX_IMAGE_PIXELS'] = '16000000'
    import psutil
    process = psutil.Process()
    process.cpu_affinity(process.cpu_affinity()[:1])
    process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    sys.path.insert(0, str(ROOT))
    from tools.offline_resources import limit_process_memory
    print(json.dumps({'memory': limit_process_memory(768), 'cpu': 1, 'priority': 'BelowNormal'}), flush=True)
    return 0 if verify(args.manifest, args.samples, args.output, args.variant) else 1


if __name__ == '__main__':
    raise SystemExit(main())
