"""独立升降草稿的源绑定、可编辑边界和旧版兼容；无设备输入。"""
from copy import deepcopy
import unittest

from src.map.patrol_routes import RouteError, parse_route_document, validate_route
from src.map.recorded_route_edit import source_digest
from src.map.recorded_vertical import canonical_vertical, preview_vertical
from tests.test_recorded_follow_api import recorded


class VerticalEditTests(unittest.TestCase):
    def setUp(self):
        self.route = recorded()
        self.track = self.route['input_track']
        self.track['intervals'] += [dict(id='fall',key='Ctrl',start=1.75,end=2.25,segment=1,phase='air'),
                                    dict(id='rise',key='Space',start=2.375,end=2.625,segment=1,phase='air')]
        self.source = deepcopy(self.route)

    def overlay(self, *rows):
        return dict(version=1,source_digest=source_digest(self.track),overrides=list(rows))

    def test_both_keys_edit_without_replacing_source_and_reset_final_override(self):
        result = preview_vertical(self.route, 'fall', 1.80, .4, world_map=None)['route']
        result = preview_vertical(result, 'rise', 2.4, .30, world_map=None)['route']
        self.assertEqual(self.route,self.source)
        self.assertEqual(result['input_track'],self.track)
        self.assertEqual([r['source_id'] for r in result['recorded_vertical']['overrides']],['fall','rise'])
        result = preview_vertical(result, 'rise', None, None, world_map=None)['route']
        result = preview_vertical(result, 'fall', None, None, world_map=None)['route']
        self.assertEqual(result,validate_route(self.route).to_dict())
        self.assertNotIn('recorded_vertical',result)

    def test_prohibits_first_space_overlap_outside_w_and_bad_duration(self):
        for case in (('Space',1.2,.3), ('fall',1.2,.3), ('fall',2.6,.5), ('fall',-.1,.4),
                     ('fall',1.8,0), ('fall',1.8,True), ('fall',float('nan'),.4), ('missing',2.,.4),
                     ('fall',1.8,None)):
            with self.subTest(case=case), self.assertRaises(ValueError):
                preview_vertical(self.route,*case,world_map=None)

    def test_ground_gap_and_merged_holds_cannot_be_edited(self):
        override = self.overlay(dict(source_id='fall',start=1.8,seconds=.4))
        for failure in ('gap','ground','merged'):
            t = deepcopy(self.track)
            if failure == 'gap':
                t['samples'] = [p for p in t['samples'] if not 1. <= p['t'] <= 2.25]
            if failure == 'ground':
                next(p for p in t['samples'] if p['t']==2.)['phase'] = 'ground'
            if failure == 'merged':
                t['intervals'].append(dict(id='finish',key='Ctrl',start=2.25,end=2.35,segment=1,phase='air'))
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                canonical_vertical(t,dict(override,source_digest=source_digest(t)))

    def test_version_downgrade_and_digest_mismatch_rejected(self):
        edited = preview_vertical(self.route, 'fall', 1.8, .4, world_map=None)['route']
        self.assertEqual(parse_route_document(dict(schema_version=3,map_id='m',route=edited),'m'),edited)
        with self.assertRaisesRegex(RouteError,'schema_version 3'):
            parse_route_document(dict(schema_version=2,map_id='m',route=edited),'m')
        edited['input_track']['reference_speed'] = 700
        with self.assertRaisesRegex(RouteError,'已变化'):
            validate_route(edited)
