# 目录式工程验收包；只从隔离 staging 根读取项目源码与前端构建。
import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

import runpy
root = Path(os.environ['KIBO_STAGE_ROOT']).resolve()
# 直接运行spec也必须遵守同一输入/素材门；本机选项不变更分发批准。
contract = runpy.run_path(str(root / 'tools/build_desktop.py'))
contract['validate_stage'](root, [path.relative_to(root).as_posix() for path in root.rglob('*') if path.is_file()],
                           local_brand=os.environ.get('APAP_LOCAL_BRAND') == '1')
datas = [(str(root / 'frontend/dist'), 'frontend/dist'),
         (str(root / 'LICENSE'), '.'), (str(root / 'NOTICE'), '.'),
         (str(root / 'LICENSE_SCOPE.md'), '.'), (str(root / 'LICENSES'), 'LICENSES'),
         (str(root / 'resources/setup-catalog.json'), 'resources'),
         (str(root / 'assets/lang'), 'assets/lang'),
         *[(str(root / name), str(Path(name).parent)) for name in sorted(contract['PROGRAM_MAP_ASSETS'])],
         (str(root / 'special_kibo_outputs/patrol_routes_baseline.json'),
          'special_kibo_outputs')]
build_info = Path(os.environ['KIBO_BUILD_INFO']).resolve()
if not build_info.is_file():
    raise RuntimeError('缺少实际构建身份，请用tools/build_desktop.py构建')
datas += [(str(build_info), '.')]
if (root / 'assets/brand/apap.ico').is_file():
    datas += [(str(root / 'assets/brand/apap.ico'), 'assets/brand')]
# 桌面后端仅使用 WebView2，不收 Android / CEF / Qt WebEngine 等多余宿主。
datas += collect_data_files('webview', includes=['js/**/*.js', 'lib/**/*.dll'])
datas += collect_data_files('pythonnet', includes=['runtime/*.dll', 'runtime/*.json'])
datas += collect_data_files('clr_loader', includes=['ffi/**/*.dll'])
# 固定四个原生宿主组件，用内容校验缓存加载，避免冻结目录程序集信任差异。
import importlib.util
import hashlib
import json
native_files=[]
for module,relative in [('pythonnet','__init__.py'),('pythonnet','runtime/Python.Runtime.dll'),
                        ('webview','lib/Microsoft.Web.WebView2.Core.dll'),('webview','lib/Microsoft.Web.WebView2.WinForms.dll')]:
    source=Path(importlib.util.find_spec(module).origin).parent/relative
    target=module+'/'+relative
    datas += [(str(source),str(Path(target).parent))]
    native_files.append(dict(path=target,size=source.stat().st_size,sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
native_manifest=Path(os.environ['KIBO_BUILD_INFO']).parent/'native-runtime-manifest.json'
native_manifest.write_text(json.dumps(native_files,indent=2)+'\n',encoding='utf-8')
datas += [(str(native_manifest),'.')]
binaries = collect_dynamic_libs('webview')
# OpenVINO按名称动态载入设备/格式插件，静态依赖分析不会自动收集CPU和ONNX插件。
# 本应用固定use_npu=False，明确提供CPU/ONNX/IR与TBB运行库，不捎带模型。
binaries += [entry for entry in collect_dynamic_libs('openvino')
             if Path(entry[0]).name in {'openvino.dll', 'openvino_intel_cpu_plugin.dll',
                 'openvino_onnx_frontend.dll', 'openvino_ir_frontend.dll', 'tbb12.dll',
                 'tbbmalloc.dll', 'tbbmalloc_proxy.dll', 'tbbbind_2_5.dll'}]
# 只读preflight通过发行包元数据校验准确版本；冻结环境也须保留这些metadata。
for distribution in ('windows-capture', 'onnxocr-ppocrv5', 'openvino', 'pywin32',
                     'opencv-python', 'numpy', 'pynput', 'comtypes'):
    datas += copy_metadata(distribution)
# 动态字符串加载的 WebSocket / uvicorn 平台后端需显式登记。
hidden = collect_submodules('uvicorn') + ['webview.platforms.winforms', 'webview.platforms.edgechromium',
    'clr', 'pythonnet', 'clr_loader', 'websockets.legacy.server', 'websockets.legacy.handshake',
    'windows_capture', 'windows_capture.windows_capture', 'onnxocr.onnx_paddleocr', 'openvino']
a = Analysis([str(root / 'app_desktop.py')], pathex=[str(root)], binaries=binaries, datas=datas,
    hiddenimports=hidden, hookspath=[], hooksconfig={}, runtime_hooks=[],
    excludes=['pytest', 'unittest', 'httpx', 'httpcore', 'certifi', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'shiboken2', 'shiboken6', 'qtpy',
              'tkinter', 'webview.platforms.qt', 'webview.platforms.gtk', 'webview.platforms.cef',
              'skibo.ui', 'skibo.webui'], noarchive=False)
# OCR代码/推理依赖可入包，权重和游戏资源仍禁止；由用户私有data-root显式提供。
a.datas = [entry for entry in a.datas if not any(piece in entry[0].replace('\\','/').lower()
    for piece in ('/models/', '.onnx', 'pywebview-android.jar', '/tests/'))]
pyz = PYZ(a.pure)
common = dict(exclude_binaries=True, debug=False, bootloader_ignore_signals=False,
              strip=False, upx=False, console=False, disable_windowed_traceback=False,
              icon=str(root / 'assets/brand/apap.ico') if (root / 'assets/brand/apap.ico').is_file() else 'NONE')
normal = EXE(pyz, a.scripts, [], name='AzurPromilia-AutoPilot', **common)
admin = EXE(pyz, a.scripts, [], name='AzurPromilia-AutoPilot-Admin', uac_admin=True, **common)
live = EXE(pyz, a.scripts, [], name='APAP-实机', uac_admin=True, **common)
collect = COLLECT(normal, admin, live, a.binaries, a.datas, strip=False, upx=False, name='AzurPromilia-AutoPilot')
