"""本批UI整理的有界隔离Mock预览：仅合成数据，不读真实配置或发游戏输入。"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM'):
        os.environ[name] = '1'
    import psutil
    process = psutil.Process()
    process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    process.cpu_affinity([process.cpu_affinity()[0]])
    from tools.offline_resources import limit_process_memory
    limit_process_memory(768)
    from tools.frontend_ui_fixture import seed_ui_fixture, create_ui_app
    import uvicorn
    from skibo.server.event_loop import LOOP_FACTORY
    with tempfile.TemporaryDirectory(prefix='apap-ui-') as directory:
        root = Path(directory)
        seed_ui_fixture(root)
        app, runtime = create_ui_app(root, token='dev', readonly=False, static_dir=ROOT/'frontend/dist')
        try:
            print('APAP隔离Mock预览 http://127.0.0.1:8875/?t=dev', flush=True)
            uvicorn.run(app, host='127.0.0.1', port=8875, log_level='warning', loop=LOOP_FACTORY)
        finally:
            runtime.shutdown()


if __name__ == '__main__':
    main()
