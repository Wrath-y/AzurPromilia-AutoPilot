"""历史运行记录与故障诊断包导出（日志 + 报告 + 故障与证据截图）。

只读取本地数据目录，在 `<data_root>/exports/` 下写出独立 ZIP 文件，
绝不修改或删除任何原始运行记录、配置或截图。
"""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

MAX_ZIP_BYTES = 150 * 1024 * 1024       # 单次导出包上限 150 MiB
MAX_LOG_FILES = 6                        # 最多附带最近 6 份非空日志
MAX_SINGLE_LOG_BYTES = 2 * 1024 * 1024   # 单份日志最多取末尾 2 MiB
RUN_ID_RE = re.compile(r'^[A-Za-z0-9._-]{1,96}$')
EXPORT_NAME_RE = re.compile(r'^APAP-diag-[A-Za-z0-9._-]{1,96}\.zip$')


def _app_version_tag() -> str:
    try:
        from skibo.github_update import CURRENT_VERSION
        raw = str(CURRENT_VERSION or '').strip()
    except Exception:
        raw = ''
    safe = re.sub(r'[^A-Za-z0-9._-]+', '', raw)[:24]
    return safe or 'dev'


def _safe_run_dir(root: Path, run_id: str | None) -> tuple[str | None, Path | None]:
    runs_root = (root / 'checkpoints' / 'short_full_patrol').resolve()
    if not runs_root.is_dir():
        return None, None
    if run_id:
        cleaned = str(run_id).strip()
        if not RUN_ID_RE.fullmatch(cleaned):
            raise ValueError('无效的运行记录 ID')
        candidate = (runs_root / cleaned).resolve()
        if candidate.parent != runs_root or not candidate.is_dir():
            raise ValueError(f'找不到运行记录：{cleaned}')
        return cleaned, candidate
    # 未指定 run_id 时自动取最近修改的 1 次运行记录
    dirs = [p for p in runs_root.iterdir() if p.is_dir() and RUN_ID_RE.fullmatch(p.name)]
    if not dirs:
        return None, None
    latest = max(dirs, key=lambda p: p.stat().st_mtime)
    return latest.name, latest


def _priority_key(rel_posix: str) -> tuple[int, str]:
    """按排障价值排序：报告/中断JSON > 故障现场截图 > 发现证据图 > 节点截图 > 过程调试图。"""
    low = rel_posix.lower()
    if low.endswith('.json') or low.endswith('.jsonl') or low.endswith('.txt'):
        return (0, rel_posix)
    if low.startswith('failure_debug/'):
        return (1, rel_posix)
    if low.startswith('special_icons/') or low.startswith('egg_evidence/'):
        return (2, rel_posix)
    if '/' not in low:
        return (3, rel_posix)
    if low.startswith('autopilot/'):
        return (5, rel_posix)
    return (4, rel_posix)


def _open_in_explorer(zip_path: Path) -> bool:
    if sys.platform != 'win32':
        return False
    try:
        subprocess.Popen(
            ['explorer.exe', f'/select,{zip_path}'],
            creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
            close_fds=True,
        )
        return True
    except OSError:
        return False


def resolve_export_file(root: Path, filename: str) -> Path:
    name = str(filename or '').strip()
    if not EXPORT_NAME_RE.fullmatch(name):
        raise ValueError('无效的导出文件名')
    exports_dir = (Path(root) / 'exports').resolve()
    target = (exports_dir / name).resolve()
    if target.parent != exports_dir or not target.is_file():
        raise FileNotFoundError('导出文件不存在')
    return target


def export_diagnostic_bundle(
    root: Path,
    *,
    run_id: str | None = None,
    run_ids: list[str] | None = None,
    environment: dict | None = None,
    open_folder: bool = False,
) -> dict:
    root = Path(root).resolve()
    resolved_runs: list[tuple[str, Path]] = []
    seen_ids: set[str] = set()
    if run_ids:
        for raw_rid in run_ids:
            rid_str = str(raw_rid or '').strip()
            if not rid_str or rid_str in seen_ids:
                continue
            r_id, r_dir = _safe_run_dir(root, rid_str)
            if r_id is not None and r_dir is not None:
                seen_ids.add(r_id)
                resolved_runs.append((r_id, r_dir))
    else:
        r_id, r_dir = _safe_run_dir(root, run_id)
        if r_id is not None and r_dir is not None:
            resolved_runs.append((r_id, r_dir))

    resolved_run_id = resolved_runs[0][0] if resolved_runs else None
    resolved_run_ids = [rid for rid, _ in resolved_runs]

    exports_dir = root / 'exports'
    exports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    if len(resolved_runs) > 1:
        tag = f'{len(resolved_runs)}runs'
    elif resolved_run_id:
        tag = resolved_run_id[:12]
    else:
        tag = 'logs'
    ver_tag = _app_version_tag()
    filename = f'APAP-diag-{ver_tag}-{tag}-{stamp}.zip'
    zip_path = exports_dir / filename

    included: list[dict] = []
    skipped: list[str] = []
    truncated = False
    written_raw_bytes = 0

    def _can_add(size: int) -> bool:
        nonlocal truncated
        if written_raw_bytes + size > MAX_ZIP_BYTES:
            truncated = True
            return False
        return True

    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        # 1. 脱敏环境诊断摘要
        if isinstance(environment, dict):
            summary_payload = {
                'checked_at': environment.get('checked_at'),
                'build': environment.get('build'),
                'runtime': environment.get('runtime'),
                'system': environment.get('system'),
                'model_source': environment.get('model_source'),
                'frontend_matches_build': environment.get('frontend_matches_build'),
                'resources': [
                    {k: row.get(k) for k in ('key', 'label', 'status', 'size', 'kind')}
                    for row in (environment.get('resources') or [])
                    if isinstance(row, dict)
                ],
            }
            raw_env = json.dumps(summary_payload, ensure_ascii=False, indent=2).encode('utf-8')
            zf.writestr('environment.json', raw_env)
            included.append({'path': 'environment.json', 'size': len(raw_env)})
            written_raw_bytes += len(raw_env)

        # 2. 当前任务配置（如存在）
        cfg_path = root / 'configs' / 'SpecialKiboScanTask.json'
        if cfg_path.is_file():
            try:
                cfg_bytes = cfg_path.read_bytes()
                if _can_add(len(cfg_bytes)):
                    zf.writestr('config/SpecialKiboScanTask.json', cfg_bytes)
                    included.append({'path': 'config/SpecialKiboScanTask.json', 'size': len(cfg_bytes)})
                    written_raw_bytes += len(cfg_bytes)
            except OSError:
                skipped.append('config/SpecialKiboScanTask.json')

        # 3. 最近运行日志与启动日志
        logs_dir = root / 'logs'
        if logs_dir.is_dir():
            log_files = [
                p for p in logs_dir.iterdir()
                if p.is_file() and p.suffix.lower() in ('.log', '.jsonl', '.txt') and p.stat().st_size > 0
            ]
            log_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for lp in log_files[:MAX_LOG_FILES]:
                try:
                    size = lp.stat().st_size
                    if size > MAX_SINGLE_LOG_BYTES:
                        with lp.open('rb') as fh:
                            fh.seek(size - MAX_SINGLE_LOG_BYTES)
                            chunk = b'...[truncated head]...\n' + fh.read(MAX_SINGLE_LOG_BYTES)
                    else:
                        chunk = lp.read_bytes()
                    if not _can_add(len(chunk)):
                        skipped.append(f'logs/{lp.name}')
                        continue
                    arc = f'logs/{lp.name}'
                    zf.writestr(arc, chunk)
                    included.append({'path': arc, 'size': len(chunk)})
                    written_raw_bytes += len(chunk)
                except OSError:
                    skipped.append(f'logs/{lp.name}')

        # 4. 指定（单条或多条）运行记录的 JSON、故障现场截图、证据图与过程图（按排障价值跨记录优先打包）
        if resolved_runs:
            all_run_entries: list[tuple[tuple[int, str], str, Path, str]] = []
            for r_id, r_dir in resolved_runs:
                for fp in r_dir.rglob('*'):
                    if not fp.is_file():
                        continue
                    rel = fp.relative_to(r_dir).as_posix()
                    all_run_entries.append((_priority_key(rel), r_id, fp, f'run/{r_id}/{rel}'))
            all_run_entries.sort(key=lambda item: (item[0][0], item[1], item[0][1]))
            for _, _, fp, arc in all_run_entries:
                try:
                    size = fp.stat().st_size
                    if not _can_add(size):
                        skipped.append(arc)
                        continue
                    zf.write(fp, arc)
                    included.append({'path': arc, 'size': size})
                    written_raw_bytes += size
                except OSError:
                    skipped.append(arc)

        # 5. 写入导出清单
        manifest = {
            'schema': 1,
            'version': ver_tag,
            'exported_at': datetime.now().isoformat(timespec='seconds'),
            'run_id': resolved_run_id,
            'run_ids': resolved_run_ids,
            'run_count': len(resolved_run_ids),
            'file_count': len(included),
            'skipped_count': len(skipped),
            'truncated': truncated,
            'max_zip_bytes': MAX_ZIP_BYTES,
            'files': included,
            'skipped': skipped[:100],
        }
        zf.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8'))

    opened = _open_in_explorer(zip_path) if open_folder else False
    return {
        'ok': True,
        'run_id': resolved_run_id,
        'run_ids': resolved_run_ids,
        'run_count': len(resolved_run_ids),
        'filename': filename,
        'size_bytes': zip_path.stat().st_size,
        'file_count': len(included) + 1,
        'skipped_count': len(skipped),
        'truncated': truncated,
        'opened_folder': opened,
        'download_url': f'/api/runs/export/{filename}',
    }


def export_discovery_evidence_bundle(
    root: Path,
    *,
    map_id: str,
    items: list[dict],
    run_ids: list[str] | None = None,
    environment: dict | None = None,
) -> dict:
    """打包用户勾选的发现记录及其小地图/浮标截图与原始观测数据，用于上传线路库核实误报与 CNN 训练。"""
    root = Path(root).resolve()
    export_dir = root / 'exports'
    export_dir.mkdir(parents=True, exist_ok=True)
    safe_map = re.sub(r'[^A-Za-z0-9._-]+', '_', str(map_id or 'map'))[:24] or 'map'
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    ver_tag = _app_version_tag()
    filename = f'APAP-diag-{ver_tag}-evidence-{safe_map}-{stamp}.zip'
    zip_path = export_dir / filename

    clean_runs: list[str] = []
    seen_runs: set[str] = set()
    for raw_rid in (run_ids or []):
        rid = str(raw_rid or '').strip()
        if rid and rid not in seen_runs and '/' not in rid and '\\' not in rid and '..' not in rid:
            seen_runs.add(rid)
            clean_runs.append(rid)
    for it in (items or []):
        if isinstance(it, dict):
            for key in ('evidence_run_id', 'run_id'):
                rid = str(it.get(key) or '').strip()
                if rid and rid not in seen_runs and '/' not in rid and '\\' not in rid and '..' not in rid:
                    seen_runs.add(rid)
                    clean_runs.append(rid)

    included: list[dict] = []
    skipped: list[str] = []
    written_bytes = 0
    max_bytes = 80 * 1024 * 1024
    truncated = False

    def _add_bytes(zf: zipfile.ZipFile, arc: str, data: bytes) -> None:
        nonlocal written_bytes
        zf.writestr(arc, data)
        included.append({'path': arc, 'size': len(data)})
        written_bytes += len(data)

    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        if environment is not None:
            _add_bytes(zf, 'environment.json', json.dumps(environment, ensure_ascii=False, indent=2).encode('utf-8'))

        selected_payload = {
            'schema': 1,
            'kind': 'discovery_evidence_bundle',
            'exported_at': datetime.now().isoformat(timespec='seconds'),
            'map_id': map_id,
            'count': len(items),
            'run_ids': clean_runs,
            'items': items,
        }
        _add_bytes(zf, 'selected_discoveries.json', json.dumps(selected_payload, ensure_ascii=False, indent=2).encode('utf-8'))

        checkpoints = root / 'checkpoints' / 'short_full_patrol'
        for rid in clean_runs:
            run_dir = checkpoints / rid
            if not run_dir.is_dir():
                continue
            for sub_name in ('special_icons', 'egg_evidence'):
                sub_dir = run_dir / sub_name
                if not sub_dir.is_dir():
                    continue
                for fp in sorted(sub_dir.rglob('*')):
                    if not fp.is_file():
                        continue
                    rel = fp.relative_to(run_dir).as_posix()
                    arc = f'evidence/{rid}/{rel}'
                    try:
                        sz = fp.stat().st_size
                    except OSError:
                        skipped.append(arc)
                        continue
                    if written_bytes + sz > max_bytes:
                        truncated = True
                        skipped.append(arc)
                        continue
                    try:
                        zf.write(fp, arc)
                        included.append({'path': arc, 'size': sz})
                        written_bytes += sz
                    except OSError:
                        skipped.append(arc)
            for meta_name in ('eggs.json', 'summary.json'):
                mp = run_dir / meta_name
                if mp.is_file():
                    arc = f'evidence/{rid}/{meta_name}'
                    sz = mp.stat().st_size
                    if sz <= 4 * 1024 * 1024 and written_bytes + sz <= max_bytes:
                        try:
                            zf.write(mp, arc)
                            included.append({'path': arc, 'size': sz})
                            written_bytes += sz
                        except OSError:
                            skipped.append(arc)

        manifest = {
            'schema': 1,
            'kind': 'discovery_evidence_bundle',
            'exported_at': datetime.now().isoformat(timespec='seconds'),
            'map_id': map_id,
            'item_count': len(items),
            'run_ids': clean_runs,
            'file_count': len(included),
            'skipped_count': len(skipped),
            'truncated': truncated,
            'files': included,
            'skipped': skipped[:100],
        }
        zf.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8'))

    return {
        'ok': True,
        'filename': filename,
        'size_bytes': zip_path.stat().st_size,
        'file_count': len(included) + 1,
        'item_count': len(items),
        'run_count': len(clean_runs),
        'truncated': truncated,
        'download_url': f'/api/runs/export/{filename}',
    }
