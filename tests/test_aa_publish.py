"""AA publish 只做内存工作；磁盘、日期、段界和退出屏障均用 Mock 验证。"""
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

from src.autopilot import SCHEME_AA, SCHEME_CONFIG_KEY
from src.autopilot.aa_report import AAReportWriter, IOContext, ReportFreezer, materialize
from src.autopilot.aa_runner import AAPatrolRunner
from src.autopilot.recorder import AARecorder
from src.map.daily_patrol import DailyPatrolStore, PatrolPoint
from src.map.wasd_navigation import NavigationError
from tests import test_autopilot_runtime as fixtures


class AAPublishTests(unittest.TestCase):
    def runner(self, directory):
        with patch.object(fixtures, 'AutopilotPatrolRunner', AAPatrolRunner):
            runner, task, world, clock = fixtures.make_runner(
                [fixtures.wp('tp', 0, 0), fixtures.wp('end', 100, 0)],
                config={SCHEME_CONFIG_KEY: SCHEME_AA}, out=Path(directory))
        task._patrol_map_id, task._wasd_session = 'map', 'session'
        task._patrol_catalog = SimpleNamespace(points=(PatrolPoint('p', (0., 0.)),))
        task._patrol_store = DailyPatrolStore(Path(directory) / 'daily.json',
            date_provider=lambda: date(2026, 11, 11))
        task._patrol_trace = Mock(side_effect=AssertionError('sync trace'))
        task._record_path_visits = Mock(side_effect=AssertionError('sync coverage'))
        runner._start((0., 0.), 1., (0., 0.))
        runner._resume()
        return runner, task, clock

    def test_publish_continues_while_disk_blocked_then_halt_drains(self):
        with TemporaryDirectory() as directory:
            runner, task, clock = self.runner(directory)
            entered, release = threading.Event(), threading.Event()
            main_thread = threading.get_ident()
            real_execute = runner.writer.backend.execute
            def blocked(*args):
                self.assertNotEqual(threading.get_ident(), main_thread)
                entered.set()
                release.wait(2.)
                return real_execute(*args)
            runner.writer.backend.execute = blocked
            try:
                runner._publish(clock.t, runner.est.state(clock.t))
                self.assertTrue(entered.wait(1.))
                clock.t += 3.1
                runner._publish(clock.t, runner.est.state(clock.t))
                self.assertEqual(len(runner.report['trajectory']), 2)
                self.assertEqual(len(runner.writer.paths), 1)
                self.assertEqual(runner.report['trajectory'][-1]['capture_timestamp'], clock.t)
                self.assertNotIn('confirmed_visits', runner.report)
                with self.assertRaises(NavigationError):
                    runner.assert_sync_reports()
                release.set()
                runner._halt()
                runner.assert_sync_reports()
                self.assertIn('p', runner.report['confirmed_visits'])
                old_epoch = runner.writer.epoch
                runner._resume()
                self.assertEqual(runner.writer.epoch, old_epoch + 1)
                self.assertEqual(runner._visit_path, [])
                task._patrol_trace.assert_not_called()
                task._record_path_visits.assert_not_called()
            finally:
                release.set()
                runner._shutdown()
            self.assertTrue(runner._aa_closed)
            self.assertIsNone(task._aa_report_runner)

    def test_io_failure_retains_batch_and_cannot_claim_flushed(self):
        with TemporaryDirectory() as directory:
            runner, task, clock = self.runner(directory)
            backend = runner.writer.backend
            with patch.object(backend, '_store', side_effect=OSError('store failed')):
                runner._publish(clock.t, runner.est.state(clock.t))
                self.assertFalse(runner._report_barrier(1.))
                self.assertIsNotNone(runner.writer.failed_batch)
                runner._aa_quiesced = True
                self.assertFalse(runner.finish_reports(1.))
                self.assertIs(task._aa_report_runner, runner)
                self.assertFalse(runner._aa_closed)
            # 失败留存，不把恢复后的存储当作已重试成功；测试显式清理线程。
            runner.pipeline.stop()
            runner.recorder.close(1.)

    def test_frozen_context_keeps_day_catalog_and_ordered_segments(self):
        with TemporaryDirectory() as directory:
            runner, task, clock = self.runner(directory)
            try:
                context = runner.writer.context
                self.assertIs(context.catalog, task._patrol_catalog.points)
                task._patrol_store.date_provider = lambda: date(2026, 11, 12)
                row = dict(path=((0., 0.), (1., 0.)), uncertainty=1., at=123., segment_id=1,
                           evidence_id='session:old')
                runner.writer.path(row)
                self.assertTrue(runner._report_barrier(1.))
                payload = json.loads(task._patrol_store.path.read_text(encoding='utf-8'))
                self.assertEqual(list(payload['days']), ['2026-11-11'])
                self.assertFalse(runner.writer.path(row))
                runner.writer.resume()
                self.assertTrue(runner.writer.path(dict(row, segment_id=2, evidence_id='session:new')))
                self.assertTrue(runner._report_barrier(1.))
            finally:
                runner._shutdown()

    def test_snapshot_incremental_trajectory_and_live_event_bound(self):
        freezer = ReportFreezer()
        auto = {'events': [{'event': 'sample', 'n': n} for n in range(8000)]}
        report = {'autopilot_routes': [auto], 'autopilot': auto,
                  'trajectory': [{'capture_timestamp': 12., 'x': 1.}],
                  'special_discoveries': [{'id': 'real-source', 'capture_timestamp': 9.}]}
        first = freezer.freeze(report)
        report['trajectory'].append({'capture_timestamp': 14., 'x': 2.})
        second = freezer.freeze(report)
        self.assertIs(second[1][0], first[1])
        self.assertIs(second[0]['autopilot'], second[0]['autopilot_routes'][0])
        self.assertEqual(len(materialize(second)['trajectory']), 2)
        self.assertEqual(second[0]['special_discoveries'][0]['capture_timestamp'], 9.)
        self.assertEqual(second[0]['autopilot']['events'], [])
        self.assertEqual(len(freezer.freeze(report, stopped=True)[0]['autopilot']['events']), 8000)

    def test_watcher_seals_without_taking_report_lock_or_consuming_tail(self):
        with TemporaryDirectory() as directory:
            runner, task, clock = self.runner(directory)
            try:
                runner._publish(clock.t, runner.est.state(clock.t))
                before = list(runner._visit_path)
                with runner.pipeline.report_lock:
                    watcher = threading.Thread(target=lambda: runner.interrupt_reports(
                        dict(status='paused/stopped', at=clock.t), timeout=1.))
                    watcher.start()
                    watcher.join(1.5)
                    self.assertFalse(watcher.is_alive())
                self.assertEqual(runner._visit_path, before)
                payload = json.loads((Path(directory) / 'interruption.json').read_text(encoding='utf-8'))
                self.assertTrue(payload['tail_pending'])
                self.assertTrue(runner.writer.sealed)
            finally:
                runner._shutdown()

    def test_shutdown_release_survives_brake_query_failure(self):
        with TemporaryDirectory() as directory:
            runner, task, clock = self.runner(directory)
            runner._exit_brake = Mock(side_effect=RuntimeError('holding query failed'))
            runner._shutdown()
            self.assertGreater(task._flight.count('release'), 0)
            self.assertTrue(runner.auto_report['pipeline_stopped'])
            self.assertIn('holding query failed', runner.auto_report['exit_brake_error'])

    def test_task_checkpoint_waits_for_writer_and_final_state_cannot_be_overwritten(self):
        from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
        with TemporaryDirectory() as directory:
            runner, task, clock = self.runner(directory)
            entered, release = threading.Event(), threading.Event()
            execute = runner.writer.backend.execute
            def blocked(*args):
                entered.set()
                release.wait(2.)
                return execute(*args)
            runner.writer.backend.execute = blocked
            try:
                runner._publish(clock.t, runner.est.state(clock.t))
                self.assertTrue(entered.wait(1.))
                with patch('src.map.patrol_report.write_summary') as write:
                    with self.assertRaises(NavigationError):
                        SpecialKiboScanTask._patrol_checkpoint(task, 'final', force=True)
                    write.assert_not_called()
                release.set()
                runner._halt()
                runner.writer.failure = 'failed batch'
                with self.assertRaises(NavigationError):
                    runner.assert_sync_reports()
                runner.writer.failure = None
                runner._shutdown()
                task._patrol_started = clock.t
                task._minimap_localizations = 0
                runner.report.update(finalized=True, finished_at='test-final')
                SpecialKiboScanTask._patrol_checkpoint(task, 'final', force=True)
                saved = json.loads((Path(directory) / 'summary.json').read_text(encoding='utf-8'))
                self.assertTrue(saved['finalized'])
                self.assertEqual(saved['status'], 'final')
                self.assertFalse(runner.recorder._thread.is_alive())
                self.assertFalse(runner.recorder.submit_reliable(lambda: None))
            finally:
                release.set()
                if not runner._aa_closed:
                    runner._shutdown()

    def test_factory_none_fails_before_motion_instead_of_sync_fallback(self):
        with TemporaryDirectory() as directory:
            with patch.object(fixtures, 'AutopilotPatrolRunner', AAPatrolRunner):
                runner, task, _, _ = fixtures.make_runner(
                    [fixtures.wp('tp', 0, 0), fixtures.wp('end', 100, 0)],
                    config={SCHEME_CONFIG_KEY: SCHEME_AA}, out=Path(directory), recorder_factory=lambda: None)
            with self.assertRaisesRegex(NavigationError, '可靠报告'):
                runner.run()
            self.assertEqual(task._flight.count('start', 'W'), 0)


if __name__ == '__main__':
    unittest.main()
