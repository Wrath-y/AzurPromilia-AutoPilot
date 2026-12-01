# -*- coding: utf-8 -*-
# ruff: noqa: RUF002
"""``self.lang`` 的静态类型声明。

只提供类型提示，运行时不起作用：

- 输入 ``self.lang.<模块>.`` 时能列出该模块的全部 key；
- hover 时显示该 key 的基准语言取值。

实际取值由 :class:`src.data.lang.LangAccessor` 的 ``__getattr__``
在运行时动态加载。
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import LangModule as _LangModuleBase
else:
    _LangModuleBase = object


class _LangAccessorTyped:
    """``self.lang`` 的类型化外观（仅类型提示，运行时动态加载）。"""
