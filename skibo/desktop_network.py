"""桌面WebView只对本机工作台绕过代理，不修改系统或其它应用设置。"""
from __future__ import annotations

import os
import re

_ARGUMENT = 'WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS'
_BYPASS = re.compile(r'''(?<!\S)--proxy-bypass-list=(?:"([^"]*)"|'([^']*)'|(\S+))''')


def configure_loopback_proxy_bypass(environ=None):
    environ = os.environ if environ is None else environ
    arguments = environ.get(_ARGUMENT, '')
    entries = []
    for match in _BYPASS.finditer(arguments):
        entries.extend(next(value for value in match.groups() if value is not None).split(';'))
    # <-loopback>会取消Chromium的回环直连，不能带入本机控制页。
    entries = [value for value in entries if value and value.lower() != '<-loopback>']
    entries = list(dict.fromkeys([*entries, '127.0.0.1', 'localhost', '[::1]']))
    remaining = _BYPASS.sub('', arguments).strip()
    environ[_ARGUMENT] = (remaining + ' ' if remaining else '') + '--proxy-bypass-list="' + ';'.join(entries) + '"'
