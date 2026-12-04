"""G13证据契约：合成临时数据，只读投影，不导入或运行真实引擎。"""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
from tools.desktop_fixture import snapshot_tree
from tools.frontend_ui_fixture import seed_ui_fixture, seed_discovery_evidence, create_ui_app, write_json
from viewer.data import ViewerData, record_classification, classification_provenance


class DiscoveryEvidenceContracts(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        seed_ui_fixture(self.root)
        seed_discovery_evidence(self.root)
        self.viewer=ViewerData(root=self.root)

    def record(self, identity, mid='island'):
        return next(row for row in self.viewer.all_sightings(mid)['sightings'] if row['id']==identity)

    def test_raw_classification_source_is_exact_record_location(self):
        source=self.record('g11-special')['classification_provenance']
        self.assertEqual(source['kind'],'record')
        self.assertEqual(source['declared_classification'],'special')
        self.assertTrue(source['file'].endswith('sightings.json'))
        self.assertEqual(source['json_pointer'],'/sightings/0/classification')
        self.assertIsNone(source['sidecar'])

    def test_unknown_sidecar_retains_evidence_but_does_not_override(self):
        record=self.record('g13-peer')
        self.assertEqual(record['classification'],'special')
        self.assertEqual(record['classification_evidence']['score'],0)
        source=record['classification_provenance']
        self.assertEqual(source['kind'],'record')
        self.assertFalse(source['sidecar']['applied'])
        self.assertEqual(source['sidecar']['json_pointer'],'/records/g13-peer')

    def test_known_sidecar_reports_adopted_file_and_pointer(self):
        record=self.record('g13-puzzle')
        source=record['classification_provenance']
        self.assertEqual(record['classification'],'puzzle')
        self.assertEqual(record['classification_evidence']['constructor'],'合成未知字段')
        self.assertEqual(source['kind'],'sidecar')
        self.assertTrue(source['sidecar']['applied'])
        self.assertTrue(source['file'].endswith('classifications.json'))
        self.assertEqual(source['json_pointer'],'/records/g13-puzzle/classification')
        self.assertEqual(source['declared_classification'],'special_kibo_candidate')

    def test_classification_json_pointer_escapes_record_key(self):
        evidence={'classification':'background'}
        source=classification_provenance({},evidence,'a/~b',Path('raw.json'),'/sightings/2',Path('review.json'))
        self.assertEqual(source['json_pointer'],'/records/a~1~0b/classification')

    def test_invalid_override_never_becomes_claimed_source(self):
        record={'classification':'special'}
        value,evidence=record_classification(record,{'x':{'classification':'invented'}},'x')
        self.assertEqual(value,'special')
        self.assertIsNone(evidence)
        source=classification_provenance(record,evidence,'x',Path('raw.json'),'/sightings/0',Path('review.json'))
        self.assertEqual(source['kind'],'record')
        self.assertIsNone(source['sidecar'])

    def test_candidate_label_is_not_guessed_as_confirmed_special(self):
        record={'classification':'special_kibo_candidate'}
        value,evidence=record_classification(record,{},'x')
        source=classification_provenance(record,evidence,'x',Path('raw.json'),'/sightings/0',Path('review.json'))
        self.assertEqual(value,'unknown')
        self.assertEqual(source['kind'],'unknown')
        self.assertEqual(source['declared_classification'],'special_kibo_candidate')

    def test_missing_classification_points_to_existing_record_not_fabricated_field(self):
        source=classification_provenance({},None,'x',Path('raw.json'),'/eggs/0',Path('review.json'))
        self.assertEqual(source['json_pointer'],'/eggs/0')
        self.assertEqual(source['kind'],'unknown')

    def test_group_keeps_individual_members_and_observation_counts(self):
        data=self.viewer.all_sightings('island')
        group=next(group for group in data['groups'] if group['position_allowed'])
        self.assertEqual(group['member_count'],2)
        self.assertEqual(group['observations'],5)
        self.assertEqual({member['id'] for member in group['members']},{'g11-special','g13-peer'})

    def test_latest_failed_observation_does_not_relabel_valid_older_anchor(self):
        record=self.record('g13-peer')
        self.assertTrue(record['position_allowed'])
        self.assertEqual(record['position'],[31,20])
        self.assertFalse(record['latest_observation_gate']['eligible'])
        self.assertEqual(record['latest_observation_gate']['reason'],'outside_trusted_radius')
        self.assertTrue(record['position_gate']['eligible'])
        self.assertEqual(record['position_provenance']['confidence'],0)

    def test_unlocated_record_retains_raw_candidate_but_does_not_publish_it(self):
        record=self.record('g13-outside')
        self.assertFalse(record['position_allowed'])
        self.assertIsNone(record['position'])
        self.assertEqual(record['raw_record']['estimated_world'],[999,999])
        self.assertEqual(record['projection_reason'],'outside_trusted_radius')

    def test_manual_confirmation_is_bound_not_automatic_gate_pass(self):
        record=self.record('g13-manual','forest')
        self.assertTrue(record['position_allowed'])
        self.assertEqual(record['position'],[90,45])
        self.assertEqual(record['position_source'],'user_confirmed_sidecar')
        self.assertIsNone(record['position_gate'])
        self.assertTrue(record['coordinate_correction']['record_fingerprint_matched'])
        self.assertEqual(record['coordinate_correction']['automatic_position_before_review'],[80,45])

    def test_mismatched_manual_anchor_never_revives_raw_automatic_position(self):
        record=self.record('g13-rejected','forest')
        self.assertFalse(record['position_allowed'])
        self.assertIsNone(record['position'])
        self.assertFalse(record['coordinate_correction']['record_fingerprint_matched'])
        self.assertEqual(record['coordinate_correction']['anchor']['position'],[999,999])
        self.assertEqual(record['coordinate_correction']['automatic_position_before_review'],[110,65])

    def test_reclassified_egg_rejects_unverified_legacy_position_but_keeps_source(self):
        before=snapshot_tree(self.root)
        sighting=self.record('g13-reclassified')
        egg=next(row for row in self.viewer.all_eggs('island')['records'] if row['id']=='g13-reclassified')
        for key in ('ref','source_provenance','classification_provenance','raw_record'):
            self.assertEqual(egg[key],sighting[key],key)
        # G13旧夹具只有零偏移和复制的玩家坐标：有观测时间，却没有独立锚点、
        # 位姿验证或误差。旧特殊发现兼容门控不等于通过蛋的坐标门控。
        raw=sighting['raw_record']
        self.assertIsInstance(raw['last_seen'],(int,float))
        self.assertNotIn('coordinate_anchor',raw)
        self.assertNotIn('player_pose_verified',raw)
        self.assertNotIn('player_pose_uncertainty_units',raw)
        self.assertEqual(raw['icon']['pixel_offset'],[0,0])
        self.assertEqual(raw['estimated_world'],raw['player_pose'])
        self.assertEqual(sighting['position'],[140,-140])
        self.assertFalse(egg['position_allowed'])
        self.assertIsNone(egg['position'])
        self.assertIsNone(egg['world_estimate'])
        self.assertIsNone(egg['player_pose'])
        self.assertIsNone(egg['position_gate'])
        self.assertEqual(egg['projection_reason'],'pose_unverified')
        self.assertEqual(egg['coordinate_decisions'][0]['timestamp'],raw['last_seen'])
        self.assertEqual(egg['coordinate_decisions'][0]['gate']['reason'],'pose_unverified')
        self.assertEqual(egg['source'],'reclassified_special')
        self.assertEqual(egg['classification'],'egg')
        self.assertEqual(snapshot_tree(self.root),before)

    def test_reclassified_egg_keeps_valid_older_anchor_when_latest_observation_fails(self):
        relative='checkpoints/short_full_patrol/g11-island-0/special_icons/classifications.json'
        document=json.loads((self.root/relative).read_text(encoding='utf-8'))
        document['records']['g13-peer']={'classification':'egg','reason':'合成合法锚点重分类'}
        write_json(self.root,relative,document)
        before=snapshot_tree(self.root)
        sighting=self.record('g13-peer')
        egg=next(row for row in self.viewer.all_eggs('island')['records'] if row['id']=='g13-peer')
        for key in ('ref','position','position_source','position_timestamp','position_provenance',
                    'position_gate','source_provenance','classification_provenance','raw_record'):
            self.assertEqual(egg[key],sighting[key],key)
        self.assertTrue(egg['position_allowed'])
        self.assertEqual(egg['position'],[31,20])
        self.assertEqual(egg['world_estimate'],[31,20])
        self.assertEqual(egg['position_source'],'coordinate_anchor')
        self.assertEqual(egg['position_timestamp'],egg['raw_record']['coordinate_anchor']['timestamp'])
        self.assertLess(egg['position_timestamp'],egg['last_seen'])
        self.assertTrue(egg['position_gate']['eligible'])
        self.assertFalse(egg['latest_observation_gate']['eligible'])
        self.assertEqual(egg['latest_observation_gate']['reason'],'outside_trusted_radius')
        self.assertIsNone(egg['player_pose'])
        self.assertEqual(egg['source'],'reclassified_special')
        self.assertEqual(egg['classification'],'egg')
        self.assertEqual(snapshot_tree(self.root),before)

    def test_egg_and_discovery_exclusions_retain_separate_sources(self):
        special=next(row for row in self.viewer.all_sightings('island')['excluded'] if row['id']=='g13-puzzle')
        egg=self.viewer.all_eggs('island')['excluded'][0]
        self.assertEqual(special['classification'],'puzzle')
        self.assertEqual(egg['classification'],'background')
        self.assertEqual(egg['source_provenance']['json_pointer'],'/eggs/1')
        self.assertEqual(egg['classification_provenance']['json_pointer'],'/records/1/classification')

    def test_source_without_summary_is_not_a_fabricated_report(self):
        record=self.record('g13-no-report')
        runs=self.viewer.state('island')['runs']
        self.assertNotIn(record['run_id'],{run['id'] for run in runs})

    def test_classification_source_refreshes_after_sidecar_replacement_or_deletion(self):
        path=self.root/'checkpoints/short_full_patrol/g11-island-0/special_icons/classifications.json'
        document=json.loads(path.read_text(encoding='utf-8'))
        document['records']['g13-puzzle']['classification']='background'
        write_json(self.root,str(path.relative_to(self.root)),document)
        self.assertEqual(self.record('g13-puzzle')['classification'],'background')
        path.unlink()
        result=self.record('g13-puzzle')
        self.assertEqual(result['classification'],'unknown')
        self.assertEqual(result['classification_provenance']['kind'],'unknown')
        self.assertIsNone(result['classification_provenance']['sidecar'])

    def test_http_evidence_fields_are_readonly_and_raw_evidence_stays_unchanged(self):
        before=snapshot_tree(self.root)
        app,runtime=create_ui_app(self.root,token='evidence-test',readonly=True,static_dir=self.root/'no-build')
        self.addCleanup(runtime.shutdown)
        with TestClient(app,base_url='http://127.0.0.1') as client:
            for mid in ('island','forest'):
                for kind in ('sightings','eggs'):
                    result=client.get(f'/api/maps/{mid}/{kind}')
                    self.assertEqual(result.status_code,200)
                    records=result.json()['data']['sightings' if kind=='sightings' else 'records']
                    self.assertTrue(all('classification_provenance' in row for row in records))
        self.assertEqual(snapshot_tree(self.root),before)

    def test_rough_estimate_falls_back_to_bearing_track_pose(self):
        # 最近一帧没有顶层位姿时，仍可用同记录方位轨迹里最后一条有位姿的观测估算。
        from viewer.data import _rough_estimate
        record = {'icon': {'bearing_deg': 175.9}, 'player_pose': None,
                  'bearing_track': [
                      {'player_pose': [100.0, 200.0], 'bearing_deg': 175.0, 'apparent_m': 48.0},
                      {'player_pose': None, 'bearing_deg': 176.0, 'apparent_m': 47.0},
                  ]}
        pos, source, pose = _rough_estimate(record, 3.2768)
        self.assertEqual(source, 'bearing_projection')
        self.assertEqual(pose, [100.0, 200.0])
        expected = [round(100.0 + math.sin(math.radians(175.0)) * 48.0 * 3.2768, 1),
                    round(200.0 + math.cos(math.radians(175.0)) * 48.0 * 3.2768, 1)]
        self.assertEqual(pos, expected)
