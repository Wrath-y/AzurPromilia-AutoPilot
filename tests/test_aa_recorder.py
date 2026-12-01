"""AA 可靠队列的真实线程替身：有界准入、失败回执和超时关闭。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest

from src.autopilot.recorder import AARecorder, Recorder


class AARecorderTests(unittest.TestCase):
    def test_blocked_writer_does_not_block_submit_or_claim_closed(self):
        with TemporaryDirectory() as directory:
            entered, release = threading.Event(), threading.Event()
            recorder = AARecorder(Path(directory), reliable_capacity=1)
            def job():
                entered.set()
                release.wait(2.)
                return 'saved'
            try:
                self.assertTrue(recorder.submit_reliable(job))
                self.assertTrue(entered.wait(1.))
                self.assertFalse(recorder.submit_reliable(lambda: 'overflow'))
                self.assertFalse(recorder.close(.01))
                self.assertFalse(recorder.summary()['closed'])
                self.assertFalse(recorder.submit_reliable(lambda: 'after_close'))
                release.set()
                self.assertTrue(recorder.close(1.))
                results = recorder.take_reliable()
                self.assertEqual(len(results), 1)
                self.assertEqual(results[0][1:], ('saved', None))
            finally:
                release.set()
                recorder.close(1.)

    def test_failure_is_not_empty_success_and_capacity_includes_results(self):
        with TemporaryDirectory() as directory:
            recorder = AARecorder(Path(directory), reliable_capacity=1)
            try:
                def fail():
                    raise OSError('fsync denied')
                self.assertTrue(recorder.submit_reliable(fail))
                self.assertTrue(recorder.wait_reliable(1.))
                self.assertFalse(recorder.submit_reliable(lambda: None))
                result = recorder.take_reliable()[0]
                self.assertIsInstance(result[2], OSError)
                self.assertTrue(recorder.submit_reliable(lambda: 42))
                self.assertTrue(recorder.wait_reliable(1.))
                self.assertEqual(recorder.take_reliable()[0][1], 42)
            finally:
                self.assertTrue(recorder.close(1.))

    def test_default_recorder_keeps_original_optional_interface(self):
        self.assertNotIn('submit_reliable', Recorder.__dict__)
        self.assertNotEqual(Recorder.close, AARecorder.close)


if __name__ == '__main__':
    unittest.main()
