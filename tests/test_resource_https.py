"""公网DNS及固定IP HTTPS的纯stub测试；不连接网络、不改代理。"""
from copy import deepcopy
from email.message import Message
import json
import socket
import ssl
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request

from skibo.resource_https import (DOH_HOST, DOH_IP, MAX_CACHE_HOSTS, MAX_DNS_BYTES,
                                  PinnedHTTPSConnection, PinnedHTTPSHandler, PublicDNS,
                                  _connect_public, _doh_query, _doh_records)

HOST = 'ap-tiles.csxylic.com'


def rows(*ips):
    return [(socket.AF_INET6 if ':' in ip else socket.AF_INET, 1, 6, '', (ip, 443)) for ip in ips]


def dns_json(host=HOST, ttl=60):
    return dict(Status=0, TC=False, Question=[dict(name=host + '.', type=1)],
                Answer=[dict(name=host + '.', type=1, TTL=ttl, data='8.8.4.4')])


def encoded(data):
    return json.dumps(data).encode('utf-8')


class PublicDNSTests(unittest.TestCase):
    def setUp(self):
        self.system_patch = patch('skibo.resource_https.socket.getaddrinfo', return_value=rows('8.8.8.8'))
        self.system = self.system_patch.start()
        self.addCleanup(self.system_patch.stop)
        self.doh_patch = patch('skibo.resource_https._doh_query', return_value=encoded(dns_json()))
        self.doh = self.doh_patch.start()
        self.addCleanup(self.doh_patch.stop)

    def test_public_system_dns_cached_and_no_doh_or_rebinding(self):
        resolver = PublicDNS([HOST])
        with patch('skibo.resource_https.time.monotonic', return_value=0):
            self.assertEqual(resolver.resolve(HOST), ('8.8.8.8',))
        self.system.return_value = rows('127.0.0.1')
        with patch('skibo.resource_https.time.monotonic', return_value=29):
            self.assertEqual(resolver.resolve(HOST), ('8.8.8.8',))
        with patch('skibo.resource_https.time.monotonic', return_value=30):
            with self.assertRaises(ValueError): resolver.resolve(HOST)
        self.assertEqual(self.system.call_count, 2)
        self.doh.assert_not_called()

    def test_only_all_fake_range_can_use_fixed_download_host_doh(self):
        for addresses in (('198.18.0.0',), ('198.18.2.193', '198.19.255.255')):
            self.system.return_value = rows(*addresses)
            self.assertEqual(PublicDNS([HOST]).resolve(HOST), ('8.8.4.4',))
        self.assertEqual(self.doh.call_count, 2)
        self.system.return_value = rows('198.18.2.193')
        with self.assertRaises(ValueError): PublicDNS(['other.example']).resolve('other.example')
        self.assertEqual(self.doh.call_count, 2)

    def test_private_reserved_mixed_empty_or_malformed_dns_never_falls_back(self):
        cases = [[], rows('127.0.0.1'), rows('10.0.0.1'), rows('172.16.0.1'), rows('192.168.1.1'),
                 rows('169.254.1.1'), rows('100.64.0.1'), rows('198.20.0.1', '198.18.0.1'),
                 rows('0.0.0.0'), rows('224.0.0.1'), rows('::1'), rows('fc00::1'),
                 rows('::ffff:127.0.0.1'), rows('::ffff:8.8.8.8'), rows('198.18.0.1', '8.8.8.8'),
                 rows('198.18.0.1', '10.0.0.1'), rows('8.8.8.8', '127.0.0.1'),
                 [(2, 1, 6, '', ('8.8.8.8', 444))], [(2, 1, 6, '', ('::1', 443))],
                 [(0, 1, 6, '', ('8.8.8.8', 443))], [None], rows('bad'), rows('8.8.8.8') * 65]
        for result in cases:
            self.system.return_value = result
            with self.subTest(result=result), self.assertRaises(ValueError): PublicDNS([HOST]).resolve(HOST)
        self.doh.assert_not_called()

    def test_system_lookup_failure_is_not_fakeip_fallback(self):
        self.system.side_effect = socket.gaierror('合成解析失败')
        with self.assertRaises(socket.gaierror): PublicDNS([HOST]).resolve(HOST)
        self.doh.assert_not_called()

    def test_whitelist_required_before_any_dns(self):
        resolver = PublicDNS([HOST])
        for host in ('other.example', '127.0.0.1', 'host/path', 'x\n.example'):
            with self.subTest(host=host), self.assertRaises(ValueError): resolver.resolve(host)
        self.system.assert_not_called()
        self.doh.assert_not_called()

    def test_public_ipv6_deduplicated_and_cached(self):
        self.system.return_value = rows('2606:4700:4700::1111', '8.8.8.8', '8.8.8.8')
        self.assertEqual(PublicDNS([HOST]).resolve(HOST), ('2606:4700:4700::1111', '8.8.8.8'))
        self.doh.assert_not_called()

    def test_doh_ttl_bounded_and_zero_not_cached(self):
        self.system.return_value = rows('198.18.2.193')
        self.doh.return_value = encoded(dns_json(ttl=10000))
        resolver = PublicDNS([HOST])
        with patch('skibo.resource_https.time.monotonic', return_value=0): resolver.resolve(HOST)
        with patch('skibo.resource_https.time.monotonic', return_value=299): resolver.resolve(HOST)
        self.assertEqual(self.doh.call_count, 1)
        with patch('skibo.resource_https.time.monotonic', return_value=300): resolver.resolve(HOST)
        self.assertEqual(self.doh.call_count, 2)
        self.doh.return_value = encoded(dns_json(ttl=0))
        resolver = PublicDNS([HOST])
        resolver.resolve(HOST); resolver.resolve(HOST)
        self.assertEqual(len(resolver._cache), 0)
        self.assertEqual(self.doh.call_count, 4)

    def test_cache_capacity_bounded(self):
        hosts = [f'h{i}.example' for i in range(MAX_CACHE_HOSTS + 1)]
        resolver = PublicDNS(hosts)
        for host in hosts: resolver.resolve(host)
        self.assertEqual(len(resolver._cache), MAX_CACHE_HOSTS)
        self.assertNotIn(hosts[0], resolver._cache)


class DoHJSONTests(unittest.TestCase):
    def test_cname_chain_matches_only_requested_name_and_public_terminal(self):
        data = dns_json()
        data['Answer'].insert(0, dict(name=HOST + '.', type=5, TTL=20, data='cdn.example.'))
        data['Answer'][1]['name'] = 'cdn.example.'
        self.assertEqual(_doh_records(encoded(data), HOST), (('8.8.4.4',), 20))

    def test_bad_status_question_ttl_records_and_address_rejected(self):
        changes = [lambda d: d.update(Status=3), lambda d: d.update(Status=True),
                   lambda d: d.update(TC=True), lambda d: d.pop('TC'),
                   lambda d: d.update(Question=[]),
                   lambda d: d['Question'][0].update(name='other.example'),
                   lambda d: d['Question'][0].update(type=28),
                   lambda d: d.update(Answer=[]), lambda d: d.update(Answer=[{}] * 33),
                   lambda d: d['Answer'][0].update(TTL=-1),
                   lambda d: d['Answer'][0].update(TTL=True),
                   lambda d: d['Answer'][0].update(TTL=2147483648),
                   lambda d: d['Answer'][0].update(type=28),
                   lambda d: d['Answer'][0].update(type=True),
                   lambda d: d['Answer'][0].update(name='other.example'),
                   lambda d: d['Answer'][0].update(data='198.18.2.193'),
                   lambda d: d['Answer'][0].update(data='127.0.0.1'),
                   lambda d: d['Answer'][0].update(data='10.0.0.1'),
                   lambda d: d['Answer'][0].update(data='2606:4700:4700::1111'),
                   lambda d: d['Answer'][0].update(data=None),
                   lambda d: d['Answer'][0].update(data='bad'),
                   lambda d: d['Answer'].append(dict(name='other.example', type=1, TTL=10, data='8.8.8.8'))]
        for change in changes:
            data = dns_json(); change(data)
            with self.subTest(data=data), self.assertRaises(ValueError): _doh_records(encoded(data), HOST)
        for raw in (b'{}', b'[]', b'null', b'bad', b'\xff', b' ' * (MAX_DNS_BYTES + 1)):
            with self.subTest(size=len(raw)), self.assertRaises(ValueError): _doh_records(raw, HOST)

    def test_cname_cycle_unrelated_record_and_private_record_never_accepted(self):
        for extra in ([dict(name=HOST, type=5, TTL=10, data=HOST)],
                      [dict(name='other.example', type=5, TTL=10, data='another.example')],
                      [dict(name=HOST, type=1, TTL=10, data='192.168.0.1')]):
            data = dns_json(); data['Answer'].extend(extra)
            with self.assertRaises(ValueError): _doh_records(encoded(data), HOST)

    def test_fixed_doh_transport_tls_endpoint_and_read_limit(self):
        connection = Mock()
        response = connection.getresponse.return_value
        response.status = 200
        headers = Message(); headers['Content-Type'] = 'application/dns-json'
        response.headers = headers
        response.read.return_value = encoded(dns_json())
        with patch('skibo.resource_https.PinnedHTTPSConnection', return_value=connection) as transport:
            self.assertEqual(_doh_query(HOST), encoded(dns_json()))
        transport.assert_called_once_with(DOH_HOST, addresses=(DOH_IP,), timeout=10)
        self.assertEqual(connection.request.call_args.args[:2], ('GET', '/resolve?name=ap-tiles.csxylic.com&type=A'))
        response.read.assert_called_once_with(MAX_DNS_BYTES + 1)
        connection.close.assert_called_once()
        for status, content_type, raw in ((302, 'application/dns-json', b''),
                                          (200, 'text/html', b''),
                                          (200, 'application/json', b'x' * (MAX_DNS_BYTES + 1))):
            response.status = status
            response.headers.replace_header('Content-Type', content_type)
            response.read.return_value = raw
            with patch('skibo.resource_https.PinnedHTTPSConnection', return_value=connection), self.assertRaises(ValueError):
                _doh_query(HOST)


class PinnedTransportTests(unittest.TestCase):
    def test_connect_socket_numeric_only_no_system_dns(self):
        connection = Mock()
        with patch('skibo.resource_https.socket.socket', return_value=connection) as factory, \
                patch('socket.getaddrinfo', side_effect=AssertionError('不能再次解析')):
            self.assertIs(_connect_public(('8.8.8.8',), 15), connection)
        factory.assert_called_once_with(socket.AF_INET, socket.SOCK_STREAM)
        connection.connect.assert_called_once_with(('8.8.8.8', 443))
        connection.settimeout.assert_called_once_with(15)

    def test_all_addresses_validated_before_first_socket_and_ipv6_numeric(self):
        for addresses in ((), ('8.8.8.8', '127.0.0.1'), ('198.18.2.193',), ('::ffff:8.8.8.8',)):
            with patch('skibo.resource_https.socket.socket') as factory, self.assertRaises(ValueError):
                _connect_public(addresses, 15)
            factory.assert_not_called()
        connection = Mock()
        with patch('skibo.resource_https.socket.socket', return_value=connection) as factory:
            _connect_public(('2606:4700:4700::1111',), 15)
        factory.assert_called_once_with(socket.AF_INET6, socket.SOCK_STREAM)
        connection.connect.assert_called_once_with(('2606:4700:4700::1111', 443, 0, 0))

    def test_connection_failure_closes_socket_and_tries_only_validated_addresses(self):
        first, second = Mock(), Mock()
        first.connect.side_effect = OSError('合成失败')
        with patch('skibo.resource_https.socket.socket', side_effect=[first, second]):
            self.assertIs(_connect_public(('8.8.8.8', '8.8.4.4'), 15), second)
        first.close.assert_called_once()
        second.connect.assert_called_once_with(('8.8.4.4', 443))

    def test_tls_uses_original_hostname_while_tcp_uses_pinned_address(self):
        connection = PinnedHTTPSConnection(HOST, addresses=('8.8.8.8',), timeout=15)
        plain, tls = Mock(), Mock()
        with patch('skibo.resource_https._connect_public', return_value=plain) as tcp, \
                patch.object(connection._context, 'wrap_socket', return_value=tls) as wrap, \
                patch('socket.getaddrinfo', side_effect=AssertionError('不能重新DNS')):
            connection.connect()
        tcp.assert_called_once_with(('8.8.8.8',), 15, None)
        wrap.assert_called_once_with(plain, server_hostname=HOST)
        self.assertIs(connection.sock, tls)
        self.assertTrue(connection._context.check_hostname)
        self.assertEqual(connection._context.verify_mode, ssl.CERT_REQUIRED)
        connection.close()

    def test_tls_failure_closes_tcp_no_unverified_retry(self):
        connection = PinnedHTTPSConnection(HOST, addresses=('8.8.8.8',), timeout=15)
        plain = Mock()
        with patch('skibo.resource_https._connect_public', return_value=plain), \
                patch.object(connection._context, 'wrap_socket', side_effect=ssl.SSLCertVerificationError('合成域名不符')):
            with self.assertRaises(ssl.SSLCertVerificationError): connection.connect()
        plain.close.assert_called_once()

    def test_unsafe_context_port_tunnel_or_changed_target_rejected(self):
        context = ssl.create_default_context()
        context.check_hostname = False
        with self.assertRaises(ValueError): PinnedHTTPSConnection(HOST, addresses=('8.8.8.8',), context=context)
        with self.assertRaises(ValueError): PinnedHTTPSConnection(HOST + ':444', addresses=('8.8.8.8',))
        connection = PinnedHTTPSConnection(HOST, addresses=('8.8.8.8',))
        with self.assertRaises(ValueError): connection.set_tunnel('other.example')
        with self.assertRaises(ValueError): connection._create_connection(('other.example', 443), 15, None)

    def test_handler_checks_url_and_host_and_cannot_use_proxy(self):
        resolver, validator = Mock(), Mock()
        resolver.resolve.return_value = ('8.8.8.8',)
        handler = PinnedHTTPSHandler(resolver, validator)
        request = Request('https://' + HOST + '/tile.webp')
        request.timeout = 15
        seen = []
        def open_connection(factory, req, **kwargs):
            seen.append(factory(HOST, timeout=15, **kwargs))
            with self.assertRaises(ValueError): factory('other.example', timeout=15, **kwargs)
            return 'response'
        with patch.object(handler, 'do_open', side_effect=open_connection):
            self.assertEqual(handler.https_open(request), 'response')
        validator.assert_called_once_with(request.full_url)
        resolver.resolve.assert_called_once_with(HOST)
        self.assertEqual(seen[0].host, HOST)
        proxied = Request('https://' + HOST + '/tile.webp')
        proxied.set_proxy('127.0.0.1:7890', 'http')
        with self.assertRaises(ValueError): handler.https_open(proxied)


if __name__ == '__main__':
    unittest.main()
