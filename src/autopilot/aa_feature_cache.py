"""AA同候选集合缓存：只复用有序瓦片阵列，原SIFT筛选/匹配/投票不变。"""
from __future__ import annotations

from collections import Counter
import time

import numpy as np

from .localizer import SiftCorridorLocalizer, TILE

VERSION = 'aa-feature-cache-v1'
MAX_CACHE_BYTES = 8 * 1024 * 1024


class FeatureCachedSiftLocalizer(SiftCorridorLocalizer):
    """每实例最近一个瓦片组合；缓存不含查询图、Fix或来源时间。"""

    def __init__(self, corridor, *, cache_enabled=True, cache_bytes=MAX_CACHE_BYTES, **kwargs):
        if type(cache_enabled) is not bool:
            raise ValueError('特征缓存开关必须为bool')
        if type(cache_bytes) is not int or not 0 <= cache_bytes <= MAX_CACHE_BYTES:
            raise ValueError('特征缓存预算必须为0至8MiB的整数')
        self.cache_enabled, self.cache_bytes = cache_enabled, cache_bytes
        self._cache = None
        self._cache_counts = Counter()
        self._peak_bytes = 0
        self.last_diagnostics = {}
        super().__init__(corridor, **kwargs)

    def clear_cache(self):
        if self._cache is not None:
            self._cache_counts['invalidations'] += 1
        self._cache = None

    def cache_stats(self):
        current = 0 if self._cache is None else self._cache[3].nbytes + self._cache[4].nbytes
        return dict(enabled=self.cache_enabled, budget_bytes=self.cache_bytes,
                    bytes=current, peak_bytes=self._peak_bytes, **dict(self._cache_counts))

    def _tile(self, tx, ty):
        if (tx, ty) not in self._tiles:
            self.clear_cache()
        tile = super()._tile(tx, ty)
        # 本实例独占的地图特征不原地修改；重建/替换对象会使组合失效。
        tile.points.setflags(write=False)
        tile.descriptors.setflags(write=False)
        return tile

    def _locate_roi(self, roi, captured_at, started, *, prior=None, search_radius=None, query_mask=None):
        self.last_diagnostics = dict(cache_enabled=self.cache_enabled, cache_hit=None,
            cache_reason='gather_not_requested', gather_ms=0., cache_bytes=self.cache_stats()['bytes'])
        return super()._locate_roi(roi, captured_at, started, prior=prior,
                                  search_radius=search_radius, query_mask=query_mask)

    def _gather(self, u0, v0, u1, v1):
        started = time.perf_counter()
        hit, reason = False, 'disabled'
        try:
            if not self.cache_enabled:
                self._cache_counts['disabled'] += 1
                return super()._gather(u0, v0, u1, v1)
            h, w = self._gray_corridor.shape
            u0, v0 = max(0.0, u0), max(0.0, v0)
            u1, v1 = min(float(w - 1), u1), min(float(h - 1), v1)
            if u1 <= u0 or v1 <= v0:
                reason = 'empty_window'
                return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
            keys = tuple((tx, ty) for ty in range(int(v0 // TILE), int(v1 // TILE) + 1)
                         for tx in range(int(u0 // TILE), int(u1 // TILE) + 1))
            tiles = tuple(self._tile(*key) for key in keys)
            cache = self._cache
            hit = (cache is not None and keys == cache[0]
                   and all(tile is previous and tile.points is points and tile.descriptors is desc
                           for tile, (previous, points, desc) in zip(tiles, cache[1])))
            nonempty = [tile for tile in tiles if len(tile.points)]
            if not nonempty:
                self.clear_cache()
                reason = 'empty_tiles'
                return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
            if not hit:
                self.clear_cache()
                self._cache_counts['misses'] += 1
                count = sum(len(tile.points) for tile in nonempty)
                points_dtype = np.result_type(*(tile.points.dtype for tile in nonempty))
                desc_dtype = np.result_type(*(tile.descriptors.dtype for tile in nonempty))
                size = count * (2 * points_dtype.itemsize + 128 * desc_dtype.itemsize)
                if size > self.cache_bytes:
                    reason = 'cache_budget_bypass'
                    self._cache_counts['budget_bypasses'] += 1
                    return super()._gather(u0, v0, u1, v1)
                points = np.concatenate([tile.points for tile in nonempty])
                desc = np.concatenate([tile.descriptors for tile in nonempty])
                points.setflags(write=False)
                desc.setflags(write=False)
                cache = (keys, tuple((tile, tile.points, tile.descriptors) for tile in tiles),
                         count, points, desc)
                self._cache = cache
                self._peak_bytes = max(self._peak_bytes, points.nbytes + desc.nbytes)
                reason = 'rebuilt'
            else:
                self._cache_counts['hits'] += 1
                reason = 'ordered_tiles_reused'
            # 在各瓦片的原dtype上比较，保持原闭区间边缘和浮点标量转换语义。
            selected = np.concatenate([
                ((tile.points[:, 0] >= u0) & (tile.points[:, 0] <= u1)
                 & (tile.points[:, 1] >= v0) & (tile.points[:, 1] <= v1))
                for tile in nonempty])
            return cache[3][selected], cache[4][selected]
        finally:
            self.last_diagnostics = dict(cache_enabled=self.cache_enabled, cache_hit=hit,
                cache_reason=reason, gather_ms=(time.perf_counter() - started) * 1000.,
                cache_bytes=self.cache_stats()['bytes'], counters=self.cache_stats())
