from concurrent.futures import ThreadPoolExecutor
import ctypes
from ctypes import wintypes
import os
import struct
import sys
from threading import Event
import unittest
from unittest.mock import patch


class FakeSendInput:
    def __init__(self, events):
        self.events = events
        self.calls = []
        self.result = None

    def __call__(self, count, inputs, cb_size):
        self.events.append('send')
        self.calls.append((count, bytes(inputs), cb_size))
        return count if self.result is None else self.result


class FakeUser32:
    def __init__(self):
        self.events = []
        self.send = FakeSendInput(self.events)

    def __getitem__(self, name):
        if name != 'SendInput':
            raise KeyError(name)
        self.events.append('resolve')
        return self.send


@unittest.skipUnless(sys.platform == 'win32', '需要 Windows 鼠标模块')
class RecordedMouseBatchNativeTests(unittest.TestCase):
    def setUp(self):
        from src.interaction import mouse

        self.fake = FakeUser32()
        self.enterContext(patch.object(mouse, 'user32', self.fake))
        self.batch = mouse.send_relative_mouse_batch

    def test_ordered_relative_packets_use_native_input_stride(self):
        values = [[17, -3], [-17, 3], [0, -8], [0, 0]]
        expected = [tuple(pair) for pair in values]
        is_64_bit = ctypes.sizeof(ctypes.c_void_p) == 8
        stride, payload_offset = (40, 8) if is_64_bit else (28, 4)
        extra_offset, extra_format = (24, '<Q') if is_64_bit else (20, '<I')

        def permission():
            self.assertEqual(self.fake.events, ['resolve'])
            count_type, pointer_type, size_type = self.fake.send.argtypes
            self.assertIs(count_type, ctypes.c_uint32)
            self.assertIs(size_type, ctypes.c_int)
            self.assertIs(self.fake.send.restype, ctypes.c_uint32)
            self.assertEqual(ctypes.sizeof(pointer_type._type_), stride)
            values[0][:] = [999, 999]
            values.clear()
            self.fake.events.append('permission')
            return True

        result = self.batch(values, permission)
        self.assertIs(type(result), int)
        self.assertEqual(result, len(expected))
        self.assertEqual(self.fake.events, ['resolve', 'permission', 'send'])
        [(count, raw, cb_size)] = self.fake.send.calls
        self.assertEqual((count, len(raw), cb_size), (len(expected), len(expected) * stride, stride))
        for i, (dx, dy) in enumerate(expected):
            base = i * stride
            payload = base + payload_offset
            self.assertEqual(struct.unpack_from('<I', raw, base), (0,))
            self.assertEqual(struct.unpack_from('<iiIII', raw, payload), (dx, dy, 0, 0x0001, 0))
            self.assertEqual(struct.unpack_from(extra_format, raw, payload + extra_offset), (0,))

    def test_permission_loss_does_not_send(self):
        def permission():
            self.assertEqual(self.fake.events, ['resolve'])
            self.fake.events.append('permission')
            return False

        self.assertEqual(self.batch([(7, 4)], permission), 0)
        self.assertEqual(self.fake.events, ['resolve', 'permission'])
        self.assertEqual(self.fake.send.calls, [])

    def test_permission_exception_propagates_without_sending(self):
        def permission():
            raise RuntimeError('permission lost')

        with self.assertRaisesRegex(RuntimeError, 'permission lost'):
            self.batch([(7, 4)], permission)
        self.assertEqual(self.fake.send.calls, [])

    def test_zero_and_partial_receipts_do_not_retry(self):
        for receipt in (0, 7):
            with self.subTest(receipt=receipt):
                self.fake.events.clear()
                self.fake.send.calls.clear()
                self.fake.send.result = receipt
                result = self.batch(((i, -i) for i in range(24)), lambda: True)
                self.assertIs(type(result), int)
                self.assertEqual(result, receipt)
                self.assertEqual(self.fake.events, ['resolve', 'send'])
                self.assertEqual([call[0] for call in self.fake.send.calls], [24])

    def test_empty_and_oversize_batches_do_not_request_permission_or_send(self):
        def permission():
            self.fail('空批或超限不应请求许可')

        def oversize_values():
            yield from [(1, 2)] * 25
            self.fail('超限后不应继续读取位移')

        for values in ([], oversize_values()):
            self.assertEqual(self.batch(values, permission), 0)
        self.assertEqual(self.fake.events, [])

    def test_out_of_range_delta_is_not_silently_wrapped(self):
        def permission():
            self.fail('无效位移不应请求许可')

        with self.assertRaises(ValueError):
            self.batch([(1 << 31, 0)], permission)
        self.assertEqual(self.fake.events, [])


class CallbackUser32:
    def __init__(self, callback):
        self._callback = callback
        self.SendInput = self['SendInput']
        self.SendInput.argtypes = (wintypes.UINT, ctypes.c_void_p, ctypes.c_int)

    def __getitem__(self, name):
        if name != 'SendInput':
            raise KeyError(name)
        # 两种查找都指向同一个本地回调；只有属性查找复用键盘包装器。
        address = ctypes.cast(self._callback, ctypes.c_void_p).value
        return ctypes.WINFUNCTYPE(ctypes.c_int)(address)


@unittest.skipUnless(sys.platform == 'win32' and os.environ.get('SKIBO_OFFLINE_CHECK') == '1',
                     '只在受保护的 Windows 离线进程验证 ctypes 原型')
class RecordedMouseBatchPrototypeTests(unittest.TestCase):
    def setUp(self):
        from pynput._util import win32
        from src.interaction import mouse

        self.win32 = win32
        self.calls = []
        self.on_mouse = lambda: True
        callback_type = ctypes.WINFUNCTYPE(wintypes.UINT, wintypes.UINT, ctypes.c_void_p,
                                           ctypes.c_int)

        def receive(count, address, cb_size):
            if not address or not 1 <= count <= 24 or cb_size != ctypes.sizeof(win32.INPUT):
                return 0
            packets = ctypes.cast(address, win32.LPINPUT)
            if packets[0].type == win32.INPUT.KEYBOARD:
                key = packets[0].value.ki
                self.calls.append(('key', key.wVk, key.dwFlags))
            else:
                self.calls.append(('mouse', tuple((packets[i].value.mi.dx, packets[i].value.mi.dy)
                                                  for i in range(count))))
                if not self.on_mouse():
                    return 0
            return count

        fake = CallbackUser32(callback_type(receive))
        self.enterContext(patch.object(mouse, 'user32', fake))
        self.send_key = fake.SendInput
        self.batch = mouse.send_relative_mouse_batch

    def key(self, press):
        # 使用 pynput 的 INPUT 与 byref 形状，不构造 Controller 或调用系统输入。
        win32 = self.win32
        flags = 0 if press else win32.KEYBDINPUT.KEYUP
        packet = win32.INPUT(type=win32.INPUT.KEYBOARD,
                             value=win32.INPUT_union(ki=win32.KEYBDINPUT(wVk=0x57, dwFlags=flags)))
        return self.send_key(1, ctypes.byref(packet), ctypes.sizeof(packet))

    def test_cached_wrapper_reproduces_previous_argument_error(self):
        self.assertEqual(self.key(True), 1)
        with patch.object(CallbackUser32, '__getitem__', return_value=self.send_key):
            self.assertEqual(self.batch([(3, -2)], lambda: True), 1)
        with self.assertRaisesRegex(ctypes.ArgumentError, r'argument 2:'):
            self.key(False)
        self.assertEqual(self.calls, [('key', 0x57, 0), ('mouse', ((3, -2),))])

    def test_batch_preserves_keyboard_prototype_during_and_after_send(self):
        entered, resume = Event(), Event()

        def hold_mouse():
            entered.set()
            return resume.wait(5)

        self.on_mouse = hold_mouse
        keyboard_prototype = self.send_key.argtypes, self.send_key.restype
        self.assertEqual(self.key(True), 1)
        with ThreadPoolExecutor(max_workers=1) as executor:
            batch = executor.submit(self.batch, [(7, -4), (-2, 6)], lambda: True)
            try:
                self.assertTrue(entered.wait(5), '鼠标回调未进入')
                self.assertEqual(self.key(False), 1)
            finally:
                resume.set()
            self.assertEqual(batch.result(timeout=5), 2)
        self.assertEqual(self.key(True), 1)
        self.assertEqual(self.key(False), 1)
        self.assertEqual((self.send_key.argtypes, self.send_key.restype), keyboard_prototype)
        up = self.win32.KEYBDINPUT.KEYUP
        self.assertEqual(self.calls, [('key', 0x57, 0), ('mouse', ((7, -4), (-2, 6))),
                                      ('key', 0x57, up), ('key', 0x57, 0), ('key', 0x57, up)])
