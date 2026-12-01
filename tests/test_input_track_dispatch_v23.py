"""只读 v22 冻结源码及选定的航线快照；设备、前台、进程身份和查找成本全部模拟。"""
import hashlib
import json
import runpy
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from src.map.input_timeline import Edge, ReplayDenied, compile_timeline
from src.tasks import input_track_replay as rt

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'out/recording-workbench-22-local-20261120/ready/code/src/tasks/input_track_replay.py'
SEED = ROOT/'out/live-replay-23-local-20261120/selected-routes.json'
AT = 20.569630999991205


class Clock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now

    def wait(self, amount):
        self.now += amount


class Rig:
    """两代真实适配器复用同一套替身。故障窗口内进程名/找窗一次 10ms，查 PID 一次 0.2ms。"""
    def __init__(self, module):
        self.clock, self.events, self.held = Clock(), [], set()
        self.hwnd, self.pid, self.live = 71, 23, True
        self.slow = self.fast = 0
        self.on_pid = lambda: None
        self.emit = lambda: True
        gui = NS(GetForegroundWindow=lambda: self.hwnd, IsIconic=lambda h: False,
                 IsWindowVisible=lambda h: True, GetClientRect=lambda h: (0,0,1920,1080),
                 GetClassName=lambda h: 'game')
        def lookup():
            self.slow += 1
            if AT <= self.clock() <= AT+.1:
                self.clock.wait(.010)
            return self.hwnd, self.pid
        def pid_check(hwnd):
            self.fast += 1
            if AT <= self.clock() <= AT+.1:
                self.clock.wait(.0002)
            self.on_pid()
            return 1, self.pid
        src = NS(classes='game', gui=gui, process=NS(GetWindowThreadProcessId=pid_check),
                 foreground=lookup, keys=lambda w: set(), key_state=lambda vk: 0)
        def send(kind, value):
            self.events.append((kind,value))
            if kind=='down': self.held.add(value.lower())
            if kind=='up': self.held.remove(value.lower())
            return self.emit()
        io = NS(hwnd_window=NS(hwnd=71), _input_lock=threading.RLock(), _pressed_keys=self.held,
                _key_identity=lambda k: k, send_key_down=lambda k, **_: send('down',k.title() if len(k)>1 else k.upper()),
                send_key_up=lambda k: send('up',k.title() if len(k)>1 else k.upper()))
        def turn(hwnd, dx, dy, **kwargs):
            assert hwnd == 71 and kwargs == dict(activate=False,steps=1,delay=0)
            return send('turn',(dx,dy))
        def old_wrapper(dx, dy, **kwargs):
            return turn(lookup()[0], dx, dy, **kwargs)
        task = NS(enabled=True, executor=NS(interaction=io,paused=False,exit_event=threading.Event()),
                  _patrol_interrupted=False, _flight=NS(interruption_reason=None), active_and_send_mouse_delta=old_wrapper)
        fg = self.fg = object.__new__(module.ForegroundIO)
        fg.window, fg.io, fg.source, fg.task = (71,23), io, src, task
        fg.vks = {k:0 for k in (*'WASD','Ctrl','Space','Shift')}
        fg.process_live, fg.send_delta = lambda: self.live, turn
        self.owner = module.Owner(fg,fg.allowed,120.,clock=self.clock)
        self.owner.valid_until = 90.
        self.diag = rt.dispatch_diagnostics()

    def run(self, edges, phase=lambda edge: True):
        rt.dispatch_edges(NS(edges=edges), self.owner, 0., phase, self.clock.wait, self.diag, self.clock)


class DispatchTests(unittest.TestCase):
    @unittest.skipUnless(OLD.is_file() and SEED.is_file(), '需要本地只读 v22 对照和已选航线快照')
    def test_same_cost_frozen_v22_stops_at_377_v23_preserves_all_2667(self):
        self.assertEqual(hashlib.sha256(OLD.read_bytes()).hexdigest(),
                         '8bd6d7483052d7100e66563087cfdcbf26a47f72d523b65c5f35cbe8635d9bd1')
        old = NS(**runpy.run_path(str(OLD)))
        track = json.loads(SEED.read_bytes())['maps']['sprout_valley']['routes']['rec-05843aad51af-all']['input_track']
        edges = compile_timeline(track,[],air_speed=907,ground_speed=0).edges
        self.assertEqual([(e.at,e.value) for e in edges[375:377]], [(AT,(9,2)),(AT,(8,2))])
        self.assertEqual(old.LATENESS, rt.LATENESS); self.assertEqual(rt.LATENESS,.045)
        rig = Rig(old)
        with self.assertRaisesRegex(ReplayDenied,'不追发'):
            for edge in edges:
                # 只省略旧时钟提前醒来时的空转；到点仍执行 v22 的 check + apply 原件。
                rig.clock.now = max(rig.clock(),edge.at)
                rig.owner.check(); rig.owner.apply(edge,0.)
        expected = [(e.kind,e.value) for e in edges]
        self.assertEqual(rig.events,expected[:376]); self.assertAlmostEqual(rig.clock()-AT,.070)
        self.assertGreater(rig.slow,376); rig.owner.close()
        rig = Rig(rt); rig.run(edges)
        self.assertEqual(len(edges),2667); self.assertEqual(rig.events,expected)
        self.assertEqual((rig.fast,rig.slow),(2667,0)); self.assertFalse(rig.held)
        self.assertEqual(rig.diag['processed'],2667); self.assertIsNone(rig.diag['first_failure'])
        self.assertEqual([r['seq'] for r in rig.diag['recent']], list(range(2668-rt.RECENT_EDGES,2668)))

    def test_late_gate_absolute_deadline_freshness_and_identity_change_between_packets(self):
        for fault in ('late','deadline','stale','focus','pid','process_exit','cancel','phase'):
            with self.subTest(fault=fault):
                rig = Rig(rt)
                def change():
                    if rig.fast != 3: return
                    if fault=='late': rig.clock.wait(.045001)
                    elif fault=='deadline': rig.owner.deadline = rig.clock()
                    elif fault=='stale': rig.owner.valid_until = rig.clock()
                    elif fault=='focus': rig.hwnd = 72
                    elif fault=='pid': rig.pid = 24
                    elif fault=='process_exit': rig.live = False
                    elif fault=='cancel': rig.fg.task.executor.exit_event.set()
                # 同 PID 但原进程句柄死亡，不能因 PID 复用而切换所有者。
                rig.on_pid = change
                edges = [Edge(0,'down','W',until=1.),Edge(.01,'turn',(9,2)),
                         Edge(.01,'turn',(8,2)),Edge(.01,'turn',(7,2))]
                with self.assertRaises(ReplayDenied):
                    rig.run(edges,lambda e: not (fault=='phase' and rig.fast==3))
                row = rig.diag['first_failure']
                self.assertEqual((row['seq'],row['same_time_seq'],row['kind'],row['value'],row['state'],row['held']),
                                 (3,2,'turn',(8,2),'not_sent',['W']))
                self.assertIsNone(row['send_at']); self.assertEqual(row['due_at'],.01)
                self.assertEqual(rig.diag['recent'][-1],row)
                if fault=='late': self.assertGreater(row['late_ms'],45.)
                self.assertEqual(rig.events,[('down','W'),('turn',(9,2))]); rig.owner.close()
                self.assertEqual(rig.events[-1],('up','W'))

    def test_sent_late_reply_vs_unconfirmed_no_retry_and_no_next_edge(self):
        for acknowledged in (True,False):
            rig=Rig(rt)
            def slow():
                rig.clock.wait(.046); return acknowledged
            rig.emit=slow
            with self.assertRaises(ReplayDenied): rig.run([Edge(.01,'turn',(8,2)), Edge(.011,'turn',(2,1))])
            row=rig.diag['first_failure']
            self.assertEqual(row['state'],'sent' if acknowledged else 'unconfirmed')
            self.assertAlmostEqual(row['send_at'],.01); self.assertAlmostEqual(row['finished_at'],.056)
            self.assertAlmostEqual(row['late_ms'],46.); self.assertEqual(rig.events,[('turn',(8,2))])

    def test_permission_diagnostics_do_not_recover_a_denied_start(self):
        from unittest.mock import patch
        for reason, change in (
            ('foreground_changed',lambda rig:setattr(rig,'hwnd',72)),
            ('task_paused',lambda rig:setattr(rig.fg.task.executor,'paused',True)),
            ('process_identity_or_lifetime_changed',lambda rig:setattr(rig,'live',False)),
            ('run_context_changed',lambda rig:setattr(rig.fg,'replay_context',lambda:False)),
        ):
            with self.subTest(reason=reason):
                rig = Rig(rt)
                rig.fg.permission_diagnostics = {}
                self.assertTrue(rig.fg.allowed())
                change(rig)
                with patch.object(rt,'CLOCK',rig.clock),self.assertRaisesRegex(ReplayDenied,'失焦、取消'):
                    rig.owner.check()
                denial = rig.fg.permission_diagnostics['first_denial']
                self.assertEqual((denial['reason'],denial['at']),(reason,0.))
                rig.hwnd = 73
                rig.clock.wait(.1)
                self.assertFalse(rig.fg.allowed())
                self.assertIs(denial,rig.fg.permission_diagnostics['first_denial'])
                rig.owner.close()
                self.assertFalse(rig.events)

    def test_waiting_up_keeps_real_watchdog_submission_time_on_cancel(self):
        rig=Rig(rt)
        def wait(delay):
            rig.clock.wait(delay)
            if rig.events == [('down','W')]:
                rig.fg.task.enabled=False
                with self.assertRaises(ReplayDenied): rig.owner.check()
        edges=[Edge(0,'down','W',until=.2), Edge(.2,'up','W'), Edge(.21,'turn',(2,1))]
        with self.assertRaises(ReplayDenied):
            rt.dispatch_edges(NS(edges=edges),rig.owner,0.,lambda e: True,wait,rig.diag,rig.clock)
        row=rig.diag['first_failure']
        self.assertEqual((row['seq'],row['kind'],row['state'],row['held']),(2,'up','sent',['W']))
        self.assertEqual((row['due_at'],row['send_at'],row['finished_at']),(.2,.02,.02))
        self.assertEqual(rig.events,[('down','W'),('up','W')]); rig.owner.close()

    def test_failed_up_receipt_not_overwritten_by_safety_retry(self):
        rig=Rig(rt)
        def release(key):
            rig.events.append(('up',key)); rig.clock.wait(.001)
            if rig.events.count(('up',key)) == 1: return False
            rig.held.remove(key.lower()); return True
        rig.fg.up=release
        with self.assertRaises(ReplayDenied): rig.run([Edge(0,'down','W',until=.1), Edge(.1,'up','W')])
        row=rig.diag['first_failure']
        self.assertEqual((row['seq'],row['state'],row['held']),(2,'unconfirmed',['W']))
        self.assertAlmostEqual(row['finished_at'],.101); self.assertAlmostEqual(row['send_at'],.1)
        self.assertEqual(rig.events,[('down','W'),('up','W'),('up','W')]); self.assertFalse(rig.held)

    def test_blocked_foreground_lookup_cannot_prevent_watchdog_release(self):
        rig=Rig(rt); released=threading.Event(); entered=threading.Event(); resume=threading.Event()
        up=rig.fg.up
        def unlock(k):
            result=up(k); released.set(); return result
        rig.fg.up=unlock
        rig.owner.apply(Edge(0,'down','W',until=.05),0.)
        def lookup():
            if threading.current_thread() is not rig.owner.watcher:
                entered.set(); resume.wait(2.)
        rig.on_pid=lookup
        def dispatch():
            try: rig.run([Edge(0,'down','D',until=1.)])
            except ReplayDenied: pass
        worker=threading.Thread(target=dispatch); worker.start(); rig.owner.watcher.start()
        try:
            self.assertTrue(entered.wait(1.)); rig.clock.now=.051
            self.assertTrue(released.wait(1.)); self.assertTrue(worker.is_alive())
        finally:
            resume.set(); worker.join(1.); rig.owner.close()
        self.assertEqual(rig.events,[('down','W'),('up','W')]); self.assertFalse(rig.held)
        self.assertEqual(rig.diag['first_failure']['state'],'not_sent')
