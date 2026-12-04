"""Tests for 2-layer regional discovery promotion (Layer 1 single-site vote + Layer 2 <=35m merge)."""
from __future__ import annotations

import math
import unittest

from viewer.data import group_sightings


UPM = 3.2768


def _ray_to(px, py, tx, ty):
    brg = math.degrees(math.atan2(tx - px, ty - py)) % 360.0
    return {'pose': [px, py], 'bearing_deg': brg, 't': 1000.0}


def _unlocated(ref, *, rays, map_id='sprout_valley', cycle=1700000000, t=1700000100.0, obs=2, run_id='r1'):
    return {
        'ref': ref,
        'id': ref,
        'run_id': run_id,
        'record_index': 0,
        'map_id': map_id,
        'cycle_start': cycle,
        'spans_refresh': False,
        'first_seen': t,
        'last_seen': t + 3.0,
        'observations': obs,
        'position': None,
        'position_allowed': False,
        'bearing_only': True,
        'discovery_state': 'unlocated',
        'position_source': None,
        'position_provenance': None,
        'coordinate_status': 'bearing_only',
        'estimated_position': None,
        'estimated_position_source': None,
        'estimated_player_pose': rays[0]['pose'] if rays else None,
        'bearing_deg': rays[0]['bearing_deg'] if rays else None,
        'player_pose': rays[0]['pose'] if rays else None,
        'bearing_track': rays,
        'world_3d_history': [],
        'world_3d_range': None,
        'triangulated_position': None,
        'suspected': True,
        'suspected_reason': None,
        'boss_suspect': None,
        'edge_clamped': True,
        'units_per_meter': UPM,
        'uncertainty_units': 10.0,
        'candidates': [],
        'position_timestamp': t,
        'evidence_image': {'status': 'unavailable'},
    }


def _located(ref, pos, *, map_id='sprout_valley', cycle=1700000000, t=1700000100.0, obs=3, suspected=True, run_id='r1'):
    return {
        'ref': ref,
        'id': ref,
        'run_id': run_id,
        'record_index': 0,
        'map_id': map_id,
        'cycle_start': cycle,
        'spans_refresh': False,
        'first_seen': t,
        'last_seen': t + 4.0,
        'observations': obs,
        'position': None if suspected else list(pos),
        'position_allowed': not suspected,
        'bearing_only': suspected,
        'discovery_state': 'unlocated' if suspected else 'located',
        'position_source': None if suspected else 'minimap_triangulation',
        'position_provenance': None,
        'coordinate_status': 'rough_estimate' if suspected else 'minimap_triangulation',
        'estimated_position': list(pos),
        'estimated_position_source': 'rough_estimate',
        'estimated_player_pose': [pos[0] - 50.0, pos[1] - 50.0],
        'bearing_deg': 45.0,
        'player_pose': [pos[0] - 50.0, pos[1] - 50.0],
        'bearing_track': [
            {'pose': [pos[0] - 50.0, pos[1] - 50.0], 'bearing_deg': 45.0, 't': t},
            {'pose': [pos[0] - 30.0, pos[1] - 60.0], 'bearing_deg': 26.6, 't': t + 1.0},
        ],
        'world_3d_history': [],
        'world_3d_range': None,
        'triangulated_position': None,
        'suspected': suspected,
        'suspected_reason': 'ray_vote_low_consensus' if suspected else None,
        'boss_suspect': None,
        'edge_clamped': True,
        'units_per_meter': UPM,
        'uncertainty_units': 10.0,
        'candidates': [],
        'position_timestamp': t,
        'evidence_image': {'status': 'unavailable'},
    }


class RegionMergeDiscoveryTests(unittest.TestCase):
    def test_single_clean_site_stays_normal_point_not_region(self):
        s1 = {'site_id': 'site_a', 'position': [0.0, 0.0]}
        s2 = {'site_id': 'site_b', 'position': [40.0 * UPM, 0.0]}
        r_a = _unlocated('u1', rays=[
            _ray_to(-80.0 * UPM, -60.0 * UPM, 0.0, 0.0),
            _ray_to(10.0 * UPM, -90.0 * UPM, 0.0, 0.0),
            _ray_to(-40.0 * UPM, 80.0 * UPM, 0.0, 0.0),
            _ray_to(60.0 * UPM, 70.0 * UPM, 0.0, 0.0),
        ], obs=4)
        groups = group_sightings([r_a], spawn_sites=[s1, s2])
        self.assertEqual(len(groups), 1)
        self.assertFalse(groups[0].get('region_merged'))
        self.assertFalse(groups[0].get('suspected'))

    def test_two_close_points_within_35m_promote_to_single_region(self):
        g1 = _located('s1', [100.0, 100.0], obs=2, suspected=True, run_id='r1')
        g2 = _located('s2', [100.0 + 25.0 * UPM, 100.0], obs=2, suspected=True, run_id='r2')
        groups = group_sightings([g1, g2], spawn_sites=[])
        self.assertEqual(len(groups), 1)
        g = groups[0]
        self.assertTrue(g.get('region_merged'))
        self.assertFalse(g.get('suspected'))
        self.assertEqual(g.get('observations'), 4)
        self.assertIsNotNone(g.get('position'))

    def test_two_points_45m_apart_stay_separate_under_35m_radius(self):
        g1 = _located('s1', [0.0, 0.0], obs=3, suspected=False, run_id='r1')
        g2 = _located('s2', [45.0 * UPM, 0.0], obs=3, suspected=False, run_id='r2')
        groups = group_sightings([g1, g2], spawn_sites=[])
        self.assertEqual(len(groups), 2)
        self.assertFalse(any(g.get('region_merged') for g in groups))

    def test_adjacent_eggs_within_35m_merge_into_regional_egg(self):
        e1 = _located('e1', [200.0, 200.0], obs=2, suspected=True, run_id='r1', cycle=1700000000)
        e2 = _located('e2', [200.0 + 25.0 * UPM, 200.0], obs=2, suspected=True, run_id='r2', cycle=1700010000)
        groups = group_sightings([e1, e2], persistent=True, spawn_sites=[])
        self.assertEqual(len(groups), 1)
        self.assertTrue(groups[0].get('region_merged'))
        self.assertFalse(groups[0].get('suspected'))


if __name__ == '__main__':
    unittest.main()
