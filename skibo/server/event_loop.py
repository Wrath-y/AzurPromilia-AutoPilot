"""桌面本机HTTP/WS循环；不修改全局策略、GUI线程或引擎线程。"""
from __future__ import annotations

import asyncio
import sys

LOOP_FACTORY = 'skibo.server.event_loop:create_event_loop'


def create_event_loop():
    """本机少量连接采用Selector，避免Windows强断时Proactor传输收尾异常。

    本服务不调度async子进程，不作为高并发通用服务器；新增这些能力时须另行评估。
    """
    if sys.platform == 'win32':
        return asyncio.SelectorEventLoop()
    return asyncio.new_event_loop()
