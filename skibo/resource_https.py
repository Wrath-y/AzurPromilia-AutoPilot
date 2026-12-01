"""资源专用公网解析与固定IP HTTPS：不信任代理fake-IP，不二次DNS。"""
from __future__ import annotations

from collections import OrderedDict
from email.utils import parsedate_to_datetime
import http.client
import ipaddress
import json
import re
import socket
import ssl
import threading
import time
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPSHandler

FAKE_NETWORK = ipaddress.ip_network('198.18.0.0/15')
DOH_DOWNLOAD_HOSTS = frozenset({
    'wiki-dev-patch-oss.oss-cn-hangzhou.aliyuncs.com',
    'wiki.biligame.com',
    'patchwiki.biligame.com',
    'promilia.wiki',
    'github.com',
    'objects.githubusercontent.com',
    'release-assets.githubusercontent.com',
})
DOH_HOST, DOH_IP = 'dns.google', '8.8.8.8'
MAX_DNS_BYTES = 64 * 1024
MAX_RECORDS = 32
MAX_CACHE_HOSTS = 16
MAX_CACHE_TTL = 300
SYSTEM_CACHE_TTL = 30


def _hostname(value):
    if not isinstance(value, str):
        raise ValueError('资源DNS域名无效')
    value = value.rstrip('.').lower()
    if (not 1 <= len(value) <= 253 or any(not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', label)
                                         for label in value.split('.'))):
        raise ValueError('资源DNS域名无效')
    return value


def _is_public(address):
    return (address.is_global and not address.is_multicast and not address.is_reserved
            and getattr(address, 'ipv4_mapped', None) is None)


def _public_ip(value):
    if not isinstance(value, str):
        raise ValueError('资源DNS地址无效')
    try:
        address = ipaddress.ip_address(value)
    except ValueError as exc:
        raise ValueError('资源DNS地址无效') from exc
    if not _is_public(address):
        raise ValueError('资源地址不能指向本机或内网')
    return address


def _connect_public(addresses, timeout, source_address=None):
    """直接创建对应地址族的socket；不能让create_connection再次查询域名。"""
    if source_address is not None:
        raise ValueError('资源连接不允许自定义本机绑定')
    addresses = tuple(_public_ip(value) for value in addresses)
    if not addresses:
        raise ValueError('资源DNS无公网地址')
    last_error = None
    for address in addresses:
        connection = socket.socket(socket.AF_INET if address.version == 4 else socket.AF_INET6, socket.SOCK_STREAM)
        try:
            connection.settimeout(timeout)
            target = (str(address), 443) if address.version == 4 else (str(address), 443, 0, 0)
            connection.connect(target)
            return connection
        except OSError as exc:
            connection.close()
            last_error = exc
    raise last_error


class PinnedHTTPSConnection(http.client.HTTPSConnection):
    """TCP固定已验证公网IP，TLS仍以原域名执行SNI及证书校验。"""
    def __init__(self, host, *, addresses, **kwargs):
        super().__init__(host, **kwargs)
        if self.port != 443:
            raise ValueError('资源HTTPS仅允许443端口')
        if not self._context.check_hostname or self._context.verify_mode != ssl.CERT_REQUIRED:
            raise ValueError('资源HTTPS必须验证域名与证书')
        pinned = tuple(str(_public_ip(value)) for value in addresses)
        def connect(address, timeout, source_address=None):
            if address != (self.host, 443) or self._tunnel_host:
                raise ValueError('资源HTTPS不允许代理或连接目标变更')
            return _connect_public(pinned, timeout, source_address)
        self._create_connection = connect

    def set_tunnel(self, *args, **kwargs):
        raise ValueError('资源HTTPS不允许代理隧道')

    def connect(self):
        try:
            super().connect()
        except BaseException:
            self.close()
            raise


def _doh_query(host):
    """固定DoH入口、固定公网IP、固定TLS域名；不跟随跳转、不读环境代理。"""
    connection = PinnedHTTPSConnection(DOH_HOST, addresses=(DOH_IP,), timeout=10)
    try:
        connection.request('GET', '/resolve?' + urlencode({'name': host, 'type': 'A'}),
                           headers={'Accept': 'application/dns-json', 'Connection': 'close'})
        response = connection.getresponse()
        if response.status != 200 or response.headers.get_content_type() not in ('application/dns-json', 'application/json'):
            raise ValueError('固定公网DNS服务响应无效')
        raw = response.read(MAX_DNS_BYTES + 1)
        if len(raw) > MAX_DNS_BYTES:
            raise ValueError('公网DNS响应超限')
        return raw
    finally:
        connection.close()


def _doh_records(raw, host):
    if not isinstance(raw, bytes) or len(raw) > MAX_DNS_BYTES:
        raise ValueError('公网DNS响应超限或格式无效')
    try:
        data = json.loads(raw)
        if (not isinstance(data, dict) or type(data.get('Status')) is not int or data['Status'] != 0
                or data.get('TC') is not False):
            raise ValueError('公网DNS查询失败或响应截断')
        question = data.get('Question')
        if (not isinstance(question, list) or len(question) != 1 or not isinstance(question[0], dict)
                or question[0].get('type') != 1 or _hostname(question[0].get('name')) != host):
            raise ValueError('公网DNS问题与请求不符')
        answers = data.get('Answer')
        if not isinstance(answers, list) or not 1 <= len(answers) <= MAX_RECORDS:
            raise ValueError('公网DNS答案为空或超限')
        aliases, records, names, ttls = {}, [], set(), []
        for row in answers:
            if not isinstance(row, dict) or type(row.get('TTL')) is not int or not 0 <= row['TTL'] <= 2147483647:
                raise ValueError('公网DNS TTL无效')
            name = _hostname(row.get('name'))
            names.add(name)
            ttls.append(row['TTL'])
            if type(row.get('type')) is not int:
                raise ValueError('公网DNS记录类型无效')
            if row['type'] == 5:
                if name in aliases:
                    raise ValueError('公网DNS别名重复')
                aliases[name] = _hostname(row.get('data'))
            elif row['type'] == 1:
                address = _public_ip(row.get('data'))
                if address.version != 4:
                    raise ValueError('公网DNS A记录地址族不符')
                records.append((name, str(address)))
            else:
                raise ValueError('公网DNS含非预期记录')
        chain, current = set(), host
        while True:
            if current in chain:
                raise ValueError('公网DNS别名循环')
            chain.add(current)
            if current not in aliases:
                break
            current = aliases[current]
        if not names.issubset(chain) or not records or any(name != current for name, _ in records):
            raise ValueError('公网DNS答案与域名不符')
        return tuple(dict.fromkeys(address for _, address in records)), min(min(ttls), MAX_CACHE_TTL)
    except (TypeError, KeyError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError('公网DNS JSON格式无效') from exc


class PublicDNS:
    def __init__(self, hosts):
        self.hosts = frozenset(_hostname(host) for host in hosts)
        self._cache = OrderedDict()
        self._lock = threading.Lock()

    def resolve(self, host):
        host = _hostname(host)
        if host not in self.hosts:
            raise ValueError('资源DNS域名不在可信清单内')
        with self._lock:
            now = time.monotonic()
            cached = self._cache.get(host)
            if cached is not None and cached[0] > now:
                self._cache.move_to_end(host)
                return cached[1]
            self._cache.pop(host, None)
            rows = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
            if not rows or len(rows) > 64:
                raise ValueError('资源DNS无地址或结果超限')
            addresses = []
            try:
                for row in rows:
                    address = ipaddress.ip_address(row[4][0])
                    if row[0] not in (socket.AF_INET, socket.AF_INET6) or row[4][1] != 443:
                        raise ValueError('资源DNS地址族或端口无效')
                    if (row[0] == socket.AF_INET) != (address.version == 4):
                        raise ValueError('资源DNS地址族不符')
                    addresses.append(address)
            except (IndexError, TypeError) as exc:
                raise ValueError('资源DNS响应格式无效') from exc
            if all(_is_public(address) for address in addresses):
                result, ttl = tuple(dict.fromkeys(str(address) for address in addresses)), SYSTEM_CACHE_TTL
            elif all(address.version == 4 and address in FAKE_NETWORK for address in addresses):
                if host not in DOH_DOWNLOAD_HOSTS:
                    raise ValueError('此资源域名不允许公网DNS回退')
                result, ttl = _doh_records(_doh_query(host), host)
            else:
                raise ValueError('资源地址不能指向本机或内网；混合fake-IP结果亦拒绝')
            if ttl:
                self._cache[host] = (time.monotonic() + ttl, result)
                while len(self._cache) > MAX_CACHE_HOSTS:
                    self._cache.popitem(last=False)
            return result


MAX_RETRY_AFTER = 30.


def retry_after_seconds(value, *, now=None, default=1.):
    """仅接受秒数或HTTP日期；服务端等待不能无限阻塞任务。"""
    try:
        if isinstance(value, str) and value.strip().isdigit():
            delay = float(value.strip())
        else:
            stamp = parsedate_to_datetime(value)
            if stamp.tzinfo is None:
                raise ValueError('HTTP日期缺少时区')
            delay = stamp.timestamp() - (time.time() if now is None else now)
        return max(0., min(MAX_RETRY_AFTER, delay))
    except (TypeError, ValueError, OverflowError, IndexError):
        return max(0., min(MAX_RETRY_AFTER, default))


def _abort_connection(connection):
    # shutdown使另一线程阻塞中的read立即结束；只操作本任务拥有的连接。
    try:
        if connection.sock is not None:
            connection.sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    connection.close()


class _PooledResponse:
    def __init__(self, pool, origin, connection, response, url):
        self.pool, self.origin, self.connection = pool, origin, connection
        self.response, self.url = response, url
        self.status = self.code = response.status
        self.msg = response.reason
        self.headers = response.headers
        self._complete = self._closed = False
        # Connection: close响应会把socket从connection转交response，取消仍需关闭它。
        self._socket = getattr(getattr(getattr(response, 'fp', None), 'raw', None), '_sock', None)

    def abort(self):
        try:
            if self._socket is not None:
                self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.close()

    def geturl(self):
        return self.url

    def getcode(self):
        return self.code

    def info(self):
        return self.headers

    def read(self, size=-1):
        try:
            # urllib的跳转处理会无界read错误页。拒绝读取错误/跳转体，连接丢弃。
            if self.status not in (200, 206):
                return b''
            data = self.response.read(size)
            if not data or self.response.isclosed():
                self._complete = True
            return data
        except BaseException:
            self.close()
            raise

    def close(self):
        if self._closed:
            return
        self._closed = True
        reusable = self._complete and not self.response.will_close
        try:
            self.response.close()
        finally:
            with self.pool._condition:
                self.pool._responses.discard(self)
            self.pool._release(self.origin, self.connection, reusable)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is not None:
            self._complete = False
        self.close()


class PinnedHTTPSPool:
    """任务私有、每origin最多两条exclusive连接；完整读完才允许复用。"""
    def __init__(self, resolver, validate_url, cancel=None, *, per_origin=2, total=4):
        if (type(per_origin) is not int or not 1 <= per_origin <= 2
                or type(total) is not int or not 1 <= total <= 4):
            raise ValueError('资源连接池大小无效')
        self.resolver, self.validate_url = resolver, validate_url
        self.cancel = cancel or threading.Event()
        self.per_origin, self.total = per_origin, total
        self._condition = threading.Condition()
        self._idle, self._owned, self._counts, self._cooldown = {}, set(), {}, {}
        self._responses = set()
        self._closed = False

    def _check(self):
        if self._closed or self.cancel.is_set():
            raise InterruptedError('资源准备已取消')

    def cooldown(self, url, value, *, default=1.):
        origin = urlsplit(url).hostname
        delay = retry_after_seconds(value, default=default)
        with self._condition:
            self._cooldown[origin] = max(self._cooldown.get(origin, 0.), time.monotonic() + delay)
            self._condition.notify_all()
        return delay

    def _acquire(self, origin, timeout):
        with self._condition:
            while True:
                self._check()
                remaining = self._cooldown.get(origin, 0.) - time.monotonic()
                if remaining <= 0:
                    idle = self._idle.get(origin, [])
                    if idle:
                        return idle.pop()
                    if self._counts.get(origin, 0) < self.per_origin:
                        if sum(self._counts.values()) >= self.total:
                            # 空闲连接不能占满其他origin的全局配额。
                            for other, connections in self._idle.items():
                                if connections:
                                    stale = connections.pop()
                                    self._owned.remove(stale)
                                    self._counts[other] -= 1
                                    stale.close()
                                    break
                        if sum(self._counts.values()) < self.total:
                            self._counts[origin] = self._counts.get(origin, 0) + 1
                            break
                self._condition.wait(min(.1, remaining) if remaining > 0 else .1)
        connection = None
        try:
            connection = PinnedHTTPSConnection(origin, addresses=self.resolver.resolve(origin), timeout=timeout)
            with self._condition:
                self._check()
                self._owned.add(connection)
            return connection
        except BaseException:
            if connection is not None:
                connection.close()
            with self._condition:
                self._counts[origin] -= 1
                self._condition.notify_all()
            raise

    def _release(self, origin, connection, reusable):
        with self._condition:
            if connection not in self._owned:
                return
            if reusable and not self._closed and not self.cancel.is_set():
                self._idle.setdefault(origin, []).append(connection)
            else:
                self._owned.remove(connection)
                self._counts[origin] -= 1
                connection.close()
            self._condition.notify_all()

    def open(self, request):
        self._check()
        self.validate_url(request.full_url)
        parsed = urlsplit(request.full_url)
        if (parsed.scheme != 'https' or parsed.port not in (None, 443) or parsed.username
                or parsed.password or request.has_proxy() or request._tunnel_host):
            raise ValueError('资源HTTPS不允许代理或目标变更')
        origin = parsed.hostname
        connection = self._acquire(origin, request.timeout)
        try:
            self._check()
            # Host/SNI均由受信原域名生成，调用者不能通过头部改变连接目标。
            headers = {key: value for key, value in request.header_items()
                       if key.lower() not in ('host', 'connection', 'proxy-authorization')}
            headers['Host'] = parsed.netloc
            headers['Connection'] = 'keep-alive'
            target = parsed.path or '/'
            if parsed.query:
                target += '?' + parsed.query
            connection.request(request.get_method(), target, body=request.data, headers=headers)
            response = connection.getresponse()
            if response.status == 429:
                self.cooldown(request.full_url, response.headers.get('Retry-After'))
            wrapped = _PooledResponse(self, origin, connection, response, request.full_url)
            with self._condition:
                if self._closed or self.cancel.is_set():
                    wrapped.abort()
                    self._check()
                self._responses.add(wrapped)
            return wrapped
        except BaseException:
            self._release(origin, connection, False)
            raise

    def close(self):
        with self._condition:
            self._closed = True
            connections = tuple(self._owned)
            responses = tuple(self._responses)
            self._owned.clear()
            self._responses.clear()
            self._idle.clear()
            self._condition.notify_all()
        for connection in connections:
            _abort_connection(connection)
        for response in responses:
            response.abort()


class PinnedHTTPSHandler(HTTPSHandler):
    def __init__(self, resolver, validate_url, *, pool=None):
        super().__init__()
        self.resolver, self.validate_url, self.pool = resolver, validate_url, pool

    def https_open(self, req):
        if self.pool is not None:
            return self.pool.open(req)
        self.validate_url(req.full_url)
        if req.has_proxy() or req._tunnel_host:
            raise ValueError('资源HTTPS不允许代理')
        expected = urlsplit(req.full_url).hostname
        def connection(host, **kwargs):
            parsed = urlsplit('https://' + host)
            if parsed.hostname != expected or parsed.port not in (None, 443):
                raise ValueError('资源HTTPS主机与请求不符')
            return PinnedHTTPSConnection(host, addresses=self.resolver.resolve(expected), **kwargs)
        return self.do_open(connection, req, context=self._context)
