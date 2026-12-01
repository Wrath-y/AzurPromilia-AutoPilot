"""D镜头朝向测量回放入口；只读原帧，不初始化任务/输入。"""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

if __name__=='__main__':
    from src.autopilot.camera_up.replay import main
    raise SystemExit(main())
