"""资源向导的隔离Mock预览，绝不创建真实输入或改用户目录。"""
from pathlib import Path
import os
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    import psutil
    process=psutil.Process();process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    process.cpu_affinity([process.cpu_affinity()[0]])
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM'):os.environ[key]='1'
    from tools.offline_resources import limit_process_memory
    limit_process_memory(768)
    from skibo.server.app import create_app
    from skibo.server.mock_runtime import MockRuntime
    from skibo.server.event_loop import LOOP_FACTORY
    import uvicorn
    with tempfile.TemporaryDirectory(prefix='apap-resource-preview-') as directory:
        root=Path(directory);runtime=MockRuntime(root)
        app=create_app(runtime,root,token='dev',readonly=True,static_dir=ROOT/'frontend/dist',allow_resource_install=True)
        try:uvicorn.run(app,host='127.0.0.1',port=8877,loop=LOOP_FACTORY,log_level='warning')
        finally:runtime.shutdown()


if __name__=='__main__':main()
