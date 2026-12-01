"""WebView本机代理隔离仅改注入环境，不触碰系统设置或网络。"""
import unittest

from skibo.desktop_network import configure_loopback_proxy_bypass


class DesktopNetworkTests(unittest.TestCase):
    def test_empty_environment_only_adds_local_bypass(self):
        env = {}
        configure_loopback_proxy_bypass(env)
        self.assertEqual(env, {'WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS':
            '--proxy-bypass-list="127.0.0.1;localhost;[::1]"'})

    def test_preserves_proxy_server_and_unrelated_flags(self):
        env = {'HTTP_PROXY': 'http://proxy.example:1234',
            'WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS': '--proxy-server=http://proxy.example:1234 --disable-features=Something'}
        configure_loopback_proxy_bypass(env)
        self.assertIn('--proxy-server=http://proxy.example:1234', env['WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS'])
        self.assertIn('--disable-features=Something', env['WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS'])
        self.assertEqual(env['HTTP_PROXY'], 'http://proxy.example:1234')

    def test_removes_loopback_subtraction_and_keeps_existing_bypasses(self):
        for value in ('"example.com;<-loopback>"', "'example.com;<-loopback>'", 'example.com;<-loopback>'):
            env = {'WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS': '--proxy-bypass-list='+value}
            configure_loopback_proxy_bypass(env)
            self.assertEqual(env['WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS'],
                '--proxy-bypass-list="example.com;127.0.0.1;localhost;[::1]"')

    def test_repeated_configuration_is_idempotent(self):
        env = {'WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS': '--some-flag --proxy-bypass-list=localhost'}
        configure_loopback_proxy_bypass(env)
        first = dict(env)
        configure_loopback_proxy_bypass(env)
        self.assertEqual(env, first)

    def test_multiple_lists_are_merged_without_changing_other_switches(self):
        env = {'WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS': '--proxy-bypass-list=one.test --other=1 --proxy-bypass-list="two.test;<-loopback>"'}
        configure_loopback_proxy_bypass(env)
        result = env['WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS']
        self.assertEqual(result.count('--proxy-bypass-list='), 1)
        self.assertIn('--other=1', result)
        self.assertIn('one.test;two.test;127.0.0.1;localhost;[::1]', result)


if __name__ == '__main__':
    unittest.main()
