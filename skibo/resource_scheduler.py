"""单协调器、有界四工作器；地图轮询交错，单origin最多两个在途任务。"""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from urllib.parse import urlsplit

from skibo.map_download import tile_urls


def interleave(groups):
    queues = deque(deque(group) for group in groups if group)
    while queues:
        group = queues.popleft()
        yield group.popleft()
        if group:
            queues.append(group)


class TileScheduler:
    def __init__(self, *, check_cancel, abort, workers=4, per_origin=2):
        if type(workers) is not int or not 1 <= workers <= 4 or type(per_origin) is not int or not 1 <= per_origin <= 2:
            raise ValueError('地图调度并发无效')
        self.check_cancel, self.abort = check_cancel, abort
        self.workers, self.per_origin = workers, per_origin

    def run(self, groups, fetch):
        waiting = deque(interleave(groups))
        active, counts = {}, Counter()
        executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix='resource-tile')
        try:
            while waiting or active:
                self.check_cancel()
                # 只保留四个future，不把整个清单排入线程池或持有全部瓦片内存。
                scans = len(waiting)
                while waiting and len(active) < self.workers and scans:
                    task = waiting.popleft()
                    origin = urlsplit(tile_urls(task[2])[0]).hostname
                    scans -= 1
                    if counts[origin] >= self.per_origin:
                        waiting.append(task)
                        continue
                    future = executor.submit(fetch, *task)
                    active[future] = origin
                    counts[origin] += 1
                if active:
                    done, _ = wait(active, timeout=.05, return_when=FIRST_COMPLETED)
                    for future in done:
                        counts[active.pop(future)] -= 1
                        future.result()
        except BaseException:
            self.abort()
            for future in active:
                future.cancel()
            raise
        finally:
            # 关闭连接后再等退出，保证成功对象落盘且不会出现孤儿写入工作器。
            executor.shutdown(wait=True, cancel_futures=True)
