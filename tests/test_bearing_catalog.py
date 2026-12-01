"""贴边方位目录推测：合成同帧证据，不把目录位置当实测。"""
from copy import deepcopy
import unittest

from src.map.site_binding import SiteBinder, qualified_site_binding


def catalog(positions):
    return dict(status='ok', map_id='fixture', fingerprint='a'*64,
        eggs=[dict(site_id=f'egg{i}', kind='egg', position=list(p)) for i, p in enumerate(positions)],
        habitats=[])


def observe(binder, *, center=(213.5, 123.), range_evidence=None):
    return binder.observe('egg', center=center, frame_size=[1920, 1080], frame_id='f1',
        captured_at=10., observation_time=1_800_000_010., context=('run', '202', 'fixture'),
        pose_evidence=dict(position=[0., 0.], stamp=10., frame_id='f1', source='minimap_sift',
            uncertainty_units=1., absolute_verified=False, north_up=True),
        now=10.1, track_id=1, range_evidence=range_evidence)


def range_proof(distance=90):
    return dict(schema=1, version='same-frame-3d-upper-bound-v1', frame_id='f1', captured_at=10.,
        context=['run', '202', 'fixture'], source='same_frame_3d_range', association='unique_category',
        category='egg', horizontal_upper_bound_m=distance+max(3.,distance*.05),
        proof=dict(icon_center=[600.,700.], text_box=[585.,730.,30.,16.], text=f'{distance}m',
            distance_m=distance, confidence=.95, distance_semantics='3d_straight_line',
            pairing='same_frame_single_category', tolerance='max(3m,5%)'))


def record(binding):
    source=binding['source_evidence'][-1]
    return dict(id='egg1', classification='egg', source='minimap', map_id='fixture',
        run_id='run', route_id='202', observations=2, unconfirmed=False,
        frame_id='f1', capture_timestamp=10., last_seen=1_800_000_010.,
        frame_size=[1920, 1080], icon=dict(center=source['center']),
        coordinate_anchor=None, fixed_site_binding=binding)


class BearingCatalogTests(unittest.TestCase):
    def test_unique_edge_candidate_has_replayable_catalog_position_without_measured_pose(self):
        binder=SiteBinder(catalog([(80., 0.)]), map_id='fixture', units_per_meter=1.)
        binding=observe(binder)
        self.assertEqual(binding['status'], 'catalog_associated')
        self.assertEqual(binding['reason'], 'unique_same_frame_bearing_catalog')
        self.assertFalse(binding['measurement'])
        self.assertEqual(binding['catalog_scope'], 'known_catalog_only_not_exhaustive')
        qualified=qualified_site_binding(record(binding), 1.)
        self.assertIsNotNone(qualified)
        self.assertEqual(qualified['position'], [80., 0.])

    def test_multiple_collinear_sites_never_choose_nearest(self):
        binder=SiteBinder(catalog([(80., 0.), (120., 0.)]), map_id='fixture', units_per_meter=1.)
        binding=observe(binder)
        self.assertEqual(binding['status'], 'ambiguous')
        self.assertEqual(binding['total_candidates'], 2)
        self.assertIsNone(binding['position'])
        self.assertIsNone(qualified_site_binding(record(binding), 1.))

    def test_same_frame_3d_range_only_excludes_horizontally_impossible_sites(self):
        binder=SiteBinder(catalog([(80., 0.), (120., 0.)]), map_id='fixture', units_per_meter=1.)
        evidence=range_proof()
        binding=observe(binder, range_evidence=evidence)
        self.assertEqual(binding['position'], [80., 0.])
        self.assertIsNotNone(qualified_site_binding(record(binding), 1.))
        bad=dict(evidence, frame_id='other')
        binder.reset()
        self.assertEqual(observe(binder, range_evidence=bad)['total_candidates'], 2)

    def test_forged_or_malformed_range_proof_falls_back_to_original_bearing(self):
        bad_proofs=[{},dict(text='90m',distance_semantics='3d')]
        for key,values in {
                'text':('90','0m','090m','9000m','91m','90m extra',None,90),
                'distance_m':(None,True,'90',float('nan'),float('inf'),89,90.1),
                'confidence':(None,True,'0.95',.84,1.01,float('nan'),float('inf')),
                'icon_center':([float('nan'),700.],[600.,float('inf')],[-1.,700.],
                               [1920.,700.],[600.,1080.],[600.],None,[True,700.]),
                'text_box':([585.,730.,float('nan'),16.],[585.,730.,30.,float('inf')],
                            [585.,730.,-1.,16.],[585.,730.,30.,0.],[585.,730.,30.,5.],
                            [585.,730.,30.,41.],[585.,700.,30.,16.],[700.,730.,30.,16.],
                            [585.,750.,30.,16.],[585.,730.,30.],None,[585.,730.,True,16.]),
                'distance_semantics':('3d','horizontal',None),
                'pairing':('nearest_icon',None),
                'tolerance':('5%',None)}.items():
            for value in values:
                proof=range_proof()['proof']
                proof[key]=value
                bad_proofs.append(proof)
        missing=range_proof()['proof']
        del missing['confidence']
        bad_proofs += [missing,dict(range_proof()['proof'],extra='untrusted')]
        evidence_values=[dict(range_proof(),proof=proof) for proof in bad_proofs]
        evidence_values += [dict(range_proof(),horizontal_upper_bound_m=value)
                            for value in (90.,94.49,94.51,True,'94.5',float('nan'),float('inf'))]
        for evidence in evidence_values:
            with self.subTest(evidence=evidence):
                binder=SiteBinder(catalog([(80.,0.),(120.,0.)]),map_id='fixture',units_per_meter=1.)
                binding=observe(binder,range_evidence=evidence)
                self.assertEqual(binding['total_candidates'],2)
                self.assertEqual(binding['status'],'ambiguous')
                self.assertIsNone(binding['range_policy']['range_evidence'])
                self.assertIsNone(binding['position'])

    def test_range_upper_bound_uses_both_tolerance_branches_and_replays_proof(self):
        from src.map.bearing_catalog import _range_evidence
        binder=SiteBinder(catalog([(80.,0.)]),map_id='fixture',units_per_meter=1.)
        binding=observe(binder)
        snapshot=binding['source_evidence'][0]
        for distance in (1,48,60,61,90,999):
            evidence=range_proof(distance)
            self.assertEqual(_range_evidence(evidence,snapshot,'egg'),evidence)
            changed=deepcopy(evidence)
            changed['horizontal_upper_bound_m']+=.001
            self.assertIsNone(_range_evidence(changed,snapshot,'egg'))
        binder.reset()
        original=record(observe(binder,range_evidence=range_proof()))
        self.assertIsNotNone(qualified_site_binding(original,1.))
        for key,value in (('confidence',.5),('text','80m'),('distance_m',80),
                          ('icon_center',[float('nan'),700.]),('text_box',[585.,700.,30.,16.])):
            changed=deepcopy(original)
            changed['fixed_site_binding']['range_policy']['range_evidence']['proof'][key]=value
            self.assertIsNone(qualified_site_binding(changed,1.))

    def test_generated_world_range_proof_is_accepted_without_projecting_world_icon(self):
        from src.perception.world_range import WorldRangeReading, WorldRangeResult, unique_range_evidence
        reading=WorldRangeReading('egg',(600.,700.),(585.,730.,30.,16.),'90m',90,.95)
        result=WorldRangeResult('f1',10.,('run','202','fixture'),0,(reading,),'ok',icon_counts={'egg':1})
        evidence=unique_range_evidence(result,label='egg',frame_id='f1',captured_at=10.,
            context=('run','202','fixture'),same_category_count=1)
        binder=SiteBinder(catalog([(80.,0.),(120.,0.)]),map_id='fixture',units_per_meter=1.)
        binding=observe(binder,range_evidence=evidence)
        self.assertEqual(binding['position'],[80.,0.])
        self.assertFalse(binding['measurement'])
        self.assertEqual(binding['source_evidence'][0]['center'],[213.5,123.])
        self.assertIsNotNone(qualified_site_binding(record(binding),1.))

    def test_tampered_position_range_or_candidate_pool_fails_replay(self):
        binder=SiteBinder(catalog([(80., 0.)]), map_id='fixture', units_per_meter=1.)
        original=record(observe(binder))
        for mutate in (lambda b: b.update(position=[999., 0.]),
                       lambda b: b['range_policy'].update(max_range_m=10.),
                       lambda b: b.update(candidate_pool_fingerprint='0'*64),
                       lambda b: b['source_evidence'][0]['pose'].update(frame_id='other')):
            changed=deepcopy(original)
            mutate(changed['fixed_site_binding'])
            self.assertIsNone(qualified_site_binding(changed, 1.))

    def test_configured_range_and_off_axis_rejection(self):
        binder=SiteBinder(catalog([(150., 0.), (50., 60.)]), map_id='fixture',
                          units_per_meter=1., discover_m=50., max_range_m=110.)
        binding=observe(binder)
        self.assertIsNone(binding['position'])
        self.assertEqual(binding['total_candidates'], 0)

    def test_retained_source_can_survive_edge_motion_but_not_context_changes(self):
        binder=SiteBinder(catalog([(80., 0.)]), map_id='fixture', units_per_meter=1.)
        row=record(observe(binder))
        row['fixed_site_binding_source']=deepcopy(row['fixed_site_binding']['source_evidence'][-1])
        row.update(frame_id='f2', capture_timestamp=10.4, last_seen=1_800_000_010.4)
        self.assertIsNotNone(qualified_site_binding(row, 1.))
        row['route_id']='203'
        self.assertIsNone(qualified_site_binding(row, 1.))


if __name__ == '__main__':
    unittest.main()
