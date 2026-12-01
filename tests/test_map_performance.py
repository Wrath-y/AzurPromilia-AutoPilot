"""G14规模/统计/失败门禁契约：仅合成临时目录、进程内HTTP和纯跟踪数据。"""
from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
from tools.desktop_fixture import snapshot_tree
from tools.map_performance_fixture import seed_performance_fixture,create_performance_app,WORKLOAD
from tools.map_performance_metrics import percentile,trace_summary,resource_summary,validate_measurement
from viewer.data import ViewerData


def trace_events(count=120,interval=8333,long_task=10000):
    result=[{'name':'process_name','pid':1,'args':{'name':'Renderer'}},
            {'name':'thread_name','pid':1,'tid':3,'args':{'name':'CrRendererMain'}}]
    for index in range(count):
        stamp=1000000+index*interval
        result.extend([
            {'name':'PipelineReporter','ph':'b','pid':1,'id2':{'local':str(index)},'ts':stamp,
             'args':{'frame_reporter':{'state':'STATE_PRESENTED_ALL'}}},
            {'name':'PipelineReporter','ph':'e','pid':1,'id2':{'local':str(index)},'ts':stamp+100,'args':{}}])
    result.append({'name':'RunTask','ph':'X','pid':1,'tid':3,'ts':1001000,'dur':long_task})
    return result


def memory_sample(heap=20000000,nodes=1000,listeners=100):
    return {'metrics':{'JSHeapUsedSize':heap},'dom':{'nodes':nodes,'jsEventListeners':listeners},
        'scene':{'canvases':[{}, {}, {}],'maps':1,'sameMap':True,'landmarksAdded':0,'landmarksRemoved':0}}


class PerformanceMetricsContracts(unittest.TestCase):
    def test_percentile_is_nearest_rank_not_callback_average(self):
        self.assertEqual(percentile(list(range(1,101)),.95),95)
        self.assertIsNone(percentile([],.95))

    def test_renderer_presentations_not_browser_or_display_ticks(self):
        events=trace_events()
        events += [{'name':'process_name','pid':2,'args':{'name':'Browser'}},
                   {'name':'Display::FrameDisplayed','ts':1000500},
                   {'name':'PipelineReporter','ph':'b','pid':2,'id2':{'local':'x'},'ts':1000000,
                    'args':{'frame_reporter':{'state':'STATE_PRESENTED_ALL'}}},
                   {'name':'PipelineReporter','ph':'e','pid':2,'id2':{'local':'x'},'ts':1000010,'args':{}}]
        result=trace_summary(events,1000000,2100000)
        self.assertEqual(result['frames_presented_all'],120)
        self.assertTrue(result['smooth_60hz_target'])

    def test_missing_pipeline_evidence_never_falls_back_to_display_or_raf(self):
        events=[{'name':'Display::FrameDisplayed','ts':1000000+i*16667} for i in range(100)]
        self.assertFalse(trace_summary(events,0,3000000)['presentation_evidence'])
        self.assertFalse(trace_summary([],0,3000000)['smooth_60hz_target'])

    def test_unfinished_or_outside_window_events_do_not_count_as_presented(self):
        events=trace_events(10)
        self.assertEqual(trace_summary(events,3000000,4000000)['frames_presented_all'],0)
        events.append({'name':'PipelineReporter','ph':'b','pid':1,'id2':{'local':'unfinished'},'ts':1000000,
                       'args':{'frame_reporter':{'state':'STATE_PRESENTED_ALL'}}})
        self.assertEqual(trace_summary(events,0,3000000)['frames_presented_all'],10)

    def test_partial_and_dropped_are_not_full_presentations(self):
        events=trace_events()
        events[2]['args']['frame_reporter']['state']='STATE_PRESENTED_PARTIAL'
        events[4]['args']['frame_reporter']['state']='STATE_DROPPED'
        result=trace_summary(events,0,3000000)
        self.assertEqual(result['frames_presented_all'],118)
        self.assertEqual(result['frames_presented_partial'],1)
        self.assertEqual(result['frames_dropped'],1)

    def test_slow_frames_or_long_main_tasks_fail_smoothness(self):
        self.assertFalse(trace_summary(trace_events(interval=40000),0,6000000)['smooth_60hz_target'])
        result=trace_summary(trace_events(long_task=100000),0,3000000)
        self.assertFalse(result['smooth_60hz_target'])
        self.assertEqual(result['long_tasks_over_50ms'],1)
        self.assertEqual(result['max_renderer_task_ms'],100)

    def test_gpu_or_other_thread_task_does_not_become_main_thread_cpu(self):
        events=trace_events()
        events.append({'name':'RunTask','ph':'X','pid':2,'tid':99,'ts':1001000,'dur':1000000})
        self.assertEqual(trace_summary(events,0,3000000)['max_renderer_task_ms'],10)

    def test_duplicate_feedback_timestamp_is_counted_once(self):
        events=trace_events()
        events.extend(copy.deepcopy(events[2:4]))
        self.assertEqual(trace_summary(events,0,3000000)['frames_presented_all'],120)

    def test_resource_limits_require_actual_gc_samples(self):
        self.assertFalse(resource_summary([])['ok'])
        samples=[memory_sample(),memory_sample(heap=21000000,nodes=1040,listeners=110)]
        self.assertTrue(resource_summary(samples)['ok'])
        samples[-1]['metrics']['JSHeapUsedSize']=None
        self.assertFalse(resource_summary(samples)['ok'])

    def test_heap_peak_not_only_final_heap_is_checked(self):
        samples=[memory_sample(),memory_sample(heap=60000000),memory_sample()]
        self.assertFalse(resource_summary(samples)['ok'])

    def test_static_marker_churn_or_canvas_growth_cannot_pass_as_memory_stability(self):
        samples=[memory_sample(),memory_sample()]
        samples[-1]['scene']['landmarksRemoved']=1
        self.assertFalse(resource_summary(samples)['ok'])
        samples[-1]=memory_sample();samples[-1]['scene']['canvases'].append({})
        self.assertFalse(resource_summary(samples)['ok'])

    def test_listener_or_node_growth_has_independent_limit(self):
        self.assertFalse(resource_summary([memory_sample(),memory_sample(listeners=200)])['ok'])
        self.assertFalse(resource_summary([memory_sample(),memory_sample(nodes=2000)])['ok'])

    def result(self):
        return {'ok':True,'errors':[],'workloadVerified':True,'actualSeconds':301,'viewer_calls':151,
            'memory':[memory_sample() for _ in range(8)],'resources':{'ok':True},
            'traces':[{'label':label,'summary':{'presentation_evidence':True,'smooth_60hz_target':True},
                       'completion':{'dataLossOccurred':False}} for label in ('initial','zoom','names','final')]}

    def test_probe_never_becomes_full_acceptance_even_with_adequate_duration(self):
        self.assertFalse(validate_measurement(self.result(),probe=True)['acceptance_ok'])
        self.assertTrue(validate_measurement(self.result())['acceptance_ok'])

    def test_short_or_partial_or_lost_trace_result_fails_acceptance(self):
        for field,value in [('actualSeconds',10),('viewer_calls',2),('memory',[]),('workloadVerified',False)]:
            result=self.result();result[field]=value
            self.assertFalse(validate_measurement(result)['acceptance_ok'])
        result=self.result();result['traces'].pop()
        self.assertFalse(validate_measurement(result)['acceptance_ok'])
        result=self.result();result['traces'][0]['completion']['dataLossOccurred']=True
        self.assertFalse(validate_measurement(result)['acceptance_ok'])

    def test_smoothness_failure_is_not_hidden_by_successful_measurement(self):
        result=self.result();result['traces'][1]['summary']['smooth_60hz_target']=False
        checked=validate_measurement(result)
        self.assertTrue(checked['measurement_complete'])
        self.assertFalse(checked['acceptance_ok'])


class PerformanceFixtureContracts(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.root=Path(temp.name);self.workload=seed_performance_fixture(self.root)
        self.viewer=ViewerData(root=self.root)

    def test_synthetic_workload_matches_declared_api_counts(self):
        self.assertEqual(self.workload,WORKLOAD)
        state=self.viewer.state('island')
        self.assertEqual(len(state['trajectory']),4000)
        self.assertEqual(len(state['route_store']['routes']),12)
        self.assertTrue(all(len(route['waypoints'])==60 for route in state['route_store']['routes']))
        self.assertEqual(state['report_coverage']['radius_units'],45)
        self.assertEqual(self.viewer.all_sightings('island')['group_count'],100)
        self.assertEqual(self.viewer.all_eggs('island')['group_count'],100)

    def test_live_target_refresh_does_not_change_fixture_or_static_payloads(self):
        before=snapshot_tree(self.root)
        app,runtime,calls=create_performance_app(self.root,token='perf-test',static_dir=self.root/'no-build')
        self.addCleanup(runtime.shutdown)
        with TestClient(app,base_url='http://127.0.0.1') as client:
            first=client.get('/api/maps/island/viewer').json()['state']
            second=client.get('/api/maps/island/viewer').json()['state']
            self.assertNotEqual(first['current_target'],second['current_target'])
            for key in ('trajectory','route_store','visited','report_coverage'):
                self.assertEqual(first[key],second[key],key)
            geometry=client.get('/api/maps/island/geometry').json()['map']
            self.assertEqual(len(geometry['spawns']),5000)
            self.assertEqual(len(geometry['teleports'])+len(geometry['bosses']),80)
        self.assertGreaterEqual(calls['viewer'],2)
        self.assertEqual(snapshot_tree(self.root),before)

    def test_security_and_readonly_are_not_disabled_for_measurement(self):
        app,runtime,_=create_performance_app(self.root,token='perf-test',static_dir=self.root/'no-build')
        self.addCleanup(runtime.shutdown)
        with TestClient(app,base_url='http://127.0.0.1') as client:
            self.assertTrue(client.get('/api/health').json()['readonly'])
            self.assertTrue(client.get('/api/health').json()['simulate'])
            self.assertEqual(client.post('/api/config',json={}).status_code,401)
            self.assertEqual(client.get('/api/health',headers={'Host':'evil.example'}).status_code,403)
