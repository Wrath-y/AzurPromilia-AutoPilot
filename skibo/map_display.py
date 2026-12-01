"""显示专用金字塔：单工作器、源身份隔离、完整层原子发布；绝不改原图/旧缓存。"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import uuid

from src.map.map_tiles import TileIndex, build_display_tiles

DISPLAY_ALGORITHM_VERSION = 'display-512-jpeg95-444-lanczos-webp-top-v1'


def file_identity(path):
    st = Path(path).stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def checked_path(path, root):
    """不接受目录逃逸、链接或Windows junction；不从缓存元数据选择源。"""
    path, root = Path(path).absolute(), Path(root).absolute()
    if not path.is_relative_to(root):
        raise ValueError('地图路径越界')
    for part in (path, *path.parents):
        if part.is_symlink() or getattr(part, 'is_junction', lambda: False)():
            raise ValueError('地图路径不可包含链接')
        if part == root:
            break
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('地图路径越界')
    return path


class MapDisplay:
    """GET仅排队/查stat。大图解码、完整hash及磁盘扫描全部在唯一后台线程。"""
    def __init__(self, root, *, catalog=None, output=None, is_busy=lambda: False):
        self.root = Path(root).resolve()
        self.is_busy = is_busy
        self.catalog = Path(catalog) if catalog else None
        self._temp = tempfile.TemporaryDirectory(prefix='apap-map-display-') if output is None else None
        self._owned = set()
        self.output = Path(self._temp.name) if self._temp else Path(output).absolute()
        try:
            self.output.mkdir(parents=True, exist_ok=True)
        except OSError:
            # 不可写安装目录回退会话temp，不回退每GET解码。
            self._temp = tempfile.TemporaryDirectory(prefix='apap-map-display-')
            self.output = Path(self._temp.name)
        self._condition = threading.Condition()
        self._jobs = OrderedDict()
        self._queue = OrderedDict()
        self._proofs = {}
        self._thread = None
        self._closed = False
        self.stats = dict(source_decodes=0, object_decodes=0, source_hashes=0, workers_peak=0)

    def register_download(self, source, entry, proofs):
        """仅资源安装工作器在exact PNG/hash及对象完整解码成功之后调用。"""
        try:
            source = checked_path(source, self.root)
            identity = file_identity(source)
            with self._condition:
                self._proofs[str(source)] = (identity, deepcopy(entry), deepcopy(proofs))
        except (OSError, ValueError):
            pass  # 下载原图安装成功不依赖显示缓存。

    def request(self, mid, source, world_size):
        if not isinstance(mid, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', mid):
            return None
        try:
            source = checked_path(source, self.root)
            if not source.is_file() or source.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp'):
                return None
            identity = file_identity(source)
            ws = tuple(float(v) for v in world_size)
            if len(ws) != 2 or any(not math.isfinite(v) or v <= 0 or v > 1e7 for v in ws):
                return None
            fingerprint = hashlib.sha256(repr((DISPLAY_ALGORITHM_VERSION, str(source), identity, ws)).encode()).hexdigest()[:24]
        except (OSError, ValueError, TypeError):
            return None
        with self._condition:
            if self._closed:
                return None
            job = self._jobs.get(mid)
            if job and job['fingerprint'] == fingerprint and job['state'] != 'cancelled':
                self._jobs.move_to_end(mid)
                return job
            if job:
                job['cancel'].set()
            while len(self._jobs) >= 4 and mid not in self._jobs:
                _, old = self._jobs.popitem(last=False)
                old['cancel'].set()
            job = dict(mid=mid, source=source, identity=identity, world_size=ws,
                       fingerprint=fingerprint, generation=uuid.uuid4().hex,
                       cancel=threading.Event(), state='preparing', index=None, error='')
            self._jobs[mid] = job
            self._queue[mid] = job
            # 已被逐出/替换的待办不积压；全进程本服务只有一个工作器。
            self._queue = OrderedDict((key, item) for key, item in self._queue.items()
                                      if self._jobs.get(key) is item)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name='map-display', daemon=True)
                self._thread.start()
            self._condition.notify()
            return job

    def _work_check(self, job):
        self._check(job)
        # 导航优先：只在工作器暂停，API/控制线程不等待。单个Pillow原生解码不可中断。
        while self.is_busy():
            self._check(job)
            job['cancel'].wait(.1)

    def _check(self, job):
        if self._closed or job['cancel'].is_set():
            raise InterruptedError('显示准备已取消')
        source = checked_path(job['source'], self.root)
        if file_identity(source) != job['identity']:
            raise InterruptedError('地图源已变化')

    def status(self, job):
        if job is None:
            return dict(ok=True, available=False, state='unavailable', tile=512)
        if job['cancel'].is_set():
            return dict(ok=True, available=False, state='cancelled', tile=512)
        try:
            self._check(job)
        except (OSError, ValueError, InterruptedError):
            return dict(ok=True, available=False, state='changed', tile=512)
        with self._condition:
            index = job['index']
            result = dict(ok=True, available=index is not None, mid=job['mid'], tile=512,
                          state=job['state'], display_revision=job['generation'],
                          fingerprint=job['fingerprint'], world_size=list(job['world_size']),
                          error=job['error'])
            if index:
                result.update(min_z=int(index.meta().get('min_z', 0)), max_z=index.real_max_z,
                              display_revision=f"{job['generation']}:{index.real_max_z}", ext=index.ext)
            return result

    def path(self, job, z, x, y, revision=''):
        if job is None or any(type(v) is not int for v in (z, x, y)):
            return None
        try:
            self._check(job)
            with self._condition:
                index = job['index']
                if index is None or not 0 <= z <= min(4, index.real_max_z) or not (0 <= x < 2**z and 0 <= y < 2**z):
                    return None
                # 旧层revision仍可读同generation完整层；源变更的旧URL必须拒绝。
                if revision and revision.split(':')[0] != job['generation']:
                    return None
                path = index.path(z, x, y)
            root = self.output if path.is_relative_to(self.output) else self.root
            path = checked_path(path, root)
            return path if path.is_file() else None
        except (OSError, ValueError, InterruptedError):
            return None

    def image_region(self, job, width, region):
        """兼容裁剪API仅组合已发布小瓦片，绝不为航行视口重新解码PNG。"""
        import io
        from PIL import Image
        if job is None:
            return b''
        status = self.status(job)
        if not status['available']:
            return b''
        x0, y0, x1, y1 = region
        dx, dy = x1-x0, y1-y0
        with self._condition:
            sw, sh = job['index'].meta().get('source_px', [8192,8192])
        ratio = sh * dy / (sw * dx)
        width = max(1, min(width, round(sw*dx), 2048))
        height = max(1, min(2048, round(width * ratio)))
        width = max(1, min(width, round(height / ratio), 2048))
        z = min(status['max_z'], max(0, int(math.floor(math.log2(max(width/dx, height/dy)/512)))))
        while True:
            n = 2**z
            left, top = int(x0*n), int(y0*n)
            right, bottom = min(n-1, math.ceil(x1*n)-1), min(n-1, math.ceil(y1*n)-1)
            if (right-left+1)*(bottom-top+1) <= 25 or z == 0:
                break
            z -= 1
        with Image.new('RGB', ((right-left+1)*512, (bottom-top+1)*512)) as mosaic:
            for y in range(top, bottom+1):
                for x in range(left, right+1):
                    path = self.path(job, z, x, y)
                    if path is None:
                        return b''
                    with Image.open(path) as tile:
                        mosaic.paste(tile, ((x-left)*512, (y-top)*512))
            box = ((x0*n-left)*512, (y0*n-top)*512, (x1*n-left)*512, (y1*n-top)*512)
            with mosaic.resize((width, height), Image.Resampling.LANCZOS, box=box) as result:
                buffer = io.BytesIO()
                result.save(buffer, 'JPEG', quality=95, subsampling=0)
                return buffer.getvalue()

    def cancel(self):
        with self._condition:
            for job in self._jobs.values():
                job['cancel'].set()
                if job['state'] == 'preparing':
                    job['state'] = 'cancelled'
            self._queue.clear()
            self._condition.notify_all()

    def close(self, timeout=3.):
        self.cancel()
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        if self._thread:
            self._thread.join(timeout)
        stopped = self._thread is None or not self._thread.is_alive()
        if stopped and self._temp:
            self._temp.cleanup()
        return stopped

    def _stored(self, job):
        pointer = checked_path(self.output / job['fingerprint'] / 'active.json', self.output)
        if not pointer.is_file() or pointer.stat().st_size > 4096:
            return None
        active = json.loads(pointer.read_text(encoding='utf-8'))
        generation = active.get('generation', '')
        if not re.fullmatch(r'[a-f0-9]{32}', generation) or active.get('identity') != list(job['identity']):
            return None
        directory = checked_path(pointer.parent / generation, self.output)
        checked_path(directory / 'meta.json', self.output)
        index = TileIndex(self.output, job['mid'], job['world_size'], tile=512, directory=directory)
        if (index.meta().get('algorithm') != DISPLAY_ALGORITHM_VERSION
                or not index.meta().get('complete') or not 0 <= index.real_max_z <= 4
                or index.tile != 512 or index.meta().get('world_size') != list(job['world_size'])
                or index.meta().get('source') != str(job['source'])):
            return None
        for z in range(index.real_max_z + 1):
            for y in range(2**z):
                self._check(job)
                for x in range(2**z):
                    if not checked_path(index.path(z, x, y), self.output).is_file():
                        return None
        job['generation'] = generation
        return index

    def _legacy(self, job):
        """旧缓存只读：仅信当前源指纹、512网格、完整层文件，不覆盖其内容。"""
        index = TileIndex(self.root, job['mid'], job['world_size'])
        checked_path(index.meta_path(), self.root)
        m = index.meta()
        if (index.tile != 512 or not m or m.get('source_size') != job['identity'][2]
                or m.get('source_mtime') != round(job['source'].stat().st_mtime, 3)
                or Path(str(m.get('source', ''))).absolute() != job['source']
                or m.get('world_size') != list(job['world_size'])
                or not 0 <= int(m.get('min_z', 0)) <= index.real_max_z <= 4):
            return None
        for z in range(int(m.get('min_z', 0)), index.real_max_z + 1):
            for y in range(2**z):
                self._check(job)
                for x in range(2**z):
                    if not checked_path(index.path(z, x, y), self.root).is_file():
                        return None
        return index

    def _objects(self, job):
        proof = self._proofs.get(str(job['source']))
        if proof and proof[0] == job['identity']:
            return proof[1], proof[2]
        # 重启后不盲信旧凭据：仅受信catalog匹配的源，工作器一次完整hash。
        if not self.catalog or not self.catalog.is_file() or self.catalog.stat().st_size > 1_000_000:
            return None
        raw = json.loads(self.catalog.read_text(encoding='utf-8'))
        for package in raw.get('packages', []):
            for entry in package.get('files', []):
                if entry.get('kind') != 'tile_recipe':
                    continue
                if checked_path(self.root / entry['path'], self.root) != job['source'] or entry['size'] != job['identity'][2]:
                    continue
                digest = hashlib.sha256()
                self.stats['source_hashes'] += 1
                with job['source'].open('rb') as handle:
                    while chunk := handle.read(1024 * 1024):
                        self._check(job)
                        digest.update(chunk)
                if digest.hexdigest() == entry['sha256']:
                    return entry, {}
        return None

    def _run(self):
        self.stats['workers_peak'] = 1
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._queue)
                if self._closed:
                    return
                _, job = self._queue.popitem(last=False)
            directory = self.output / job['fingerprint'] / job['generation']
            try:
                self._check(job)
                try:
                    legacy = self._stored(job) or self._legacy(job)
                except (OSError, ValueError, KeyError, TypeError):
                    legacy = None
                if legacy:
                    with self._condition:
                        job.update(index=legacy, state='ready')
                    continue
                self._work_check(job)
                try:
                    objects = self._objects(job)
                except (OSError, ValueError, KeyError, TypeError):
                    objects = None
                index = TileIndex(self.output, job['mid'], job['world_size'], tile=512,
                                  max_z=4, directory=directory)
                def publish(meta):
                    self._check(job)
                    snapshot = TileIndex(self.output, job['mid'], job['world_size'], tile=512,
                                         max_z=4, directory=directory)
                    snapshot._meta = dict(meta)
                    with self._condition:
                        job['index'] = snapshot
                self._work_check(job)
                self._owned.add(directory)
                build_display_tiles(job['source'], index, check_cancel=lambda: self._work_check(job),
                                    publish=publish, objects=objects, object_root=self.root,
                                    stats=self.stats)
                self._check(job)
                final = {**job['index'].meta(), 'complete': True, 'algorithm': DISPLAY_ALGORITHM_VERSION}
                temporary = directory / '.complete.part'
                temporary.write_text(json.dumps(final), encoding='utf-8')
                os.replace(temporary, directory / 'meta.json')
                pointer = directory.parent / ('.active.' + job['generation'])
                pointer.write_text(json.dumps(dict(generation=job['generation'], identity=job['identity'])), encoding='utf-8')
                self._check(job)
                os.replace(pointer, directory.parent / 'active.json')
                with self._condition:
                    job['state'] = 'ready'
            except InterruptedError:
                with self._condition:
                    job.update(state='cancelled', index=None)
                shutil.rmtree(directory, ignore_errors=True)
            except Exception:
                # 已发布的低层可继续用；失败不回退到每GET解码原PNG。
                with self._condition:
                    job.update(state='failed', error='显示准备失败；可重新扫描地图。')
            finally:
                # 只清理本服务创建的过期generation，旧用户缓存永远不删。
                with self._condition:
                    live = {item['generation'] for item in self._jobs.values()}
                for old in tuple(self._owned):
                    if old.name not in live:
                        shutil.rmtree(old, ignore_errors=True)
                        self._owned.discard(old)
