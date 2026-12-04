"""模块开关、评分元数据与组合指纹是纯合同，不加载模型或输入。"""
from copy import deepcopy
import json
import unittest

from src import experiment_registry as registry


class ExperimentRegistryTests(unittest.TestCase):
    def test_missing_keys_keep_current_aa_and_shadows_off(self):
        selected = registry.selection({})
        self.assertEqual({k:selected[k] for k in ('report','hold','turn','intake')},
                         dict(report='async',hold='before_yaw',turn='continuous',intake='timely'))
        self.assertTrue(all(value=='off' for key,value in selected.items() if key.endswith('_shadow')))
        self.assertEqual(selected['icon_tracking'], 'multitracked')
        self.assertEqual(selected['site_binding'], 'catalog_site')
        self.assertNotIn('smooth_altitude', selected)
        self.assertEqual(selected['scale_retry'], 'off')
        self.assertEqual(selected['deferred_altitude_recovery'], 'off')
        self.assertEqual(selected['queued_terrain_trim'], 'projected')
        self.assertEqual(selected['transit_climb_clearance'], 'crest')
        self.assertEqual(selected['anchored_terrain_fix'], 'paired')
        self.assertEqual(selected['pivot_fix_window'], 'bounded')
        self.assertEqual(selected['pivot_quiet_origin'], 'capture_verified')
        self.assertEqual(selected['stopped_obstacle_clearance'], 'visual_once')
        self.assertEqual(selected['departure_clearance'], 'split')

    def test_strict_values_and_independent_module_changes(self):
        config = dict(registry.DEFAULTS)
        for item in registry.MODULES:
            old = registry.selection(config)
            for variant in item['variants']:
                changed = dict(config, **{item['key']:variant['value']})
                selected = registry.selection(changed)
                self.assertEqual(selected[item['id']],variant['value'])
                self.assertEqual({k:v for k,v in selected.items() if k!=item['id']},
                                 {k:v for k,v in old.items() if k!=item['id']})
            for bad in (True,1,None,[],{},'unknown'):
                with self.assertRaises(ValueError):
                    registry.validate_value(item['key'],bad)

    def test_catalog_is_detached_and_scores_keep_unknown_distinct_from_zero(self):
        catalog = registry.catalog()
        self.assertEqual(catalog['score_scale']['min'],-2)
        self.assertEqual(catalog['score_scale']['max'],2)
        values=[]
        for module in catalog['modules']:
            for variant in module['variants']:
                self.assertIn(variant['expected_score'],range(-2,3))
                self.assertTrue(variant['measured_score'] is None or variant['measured_score'] in range(-2,3))
                values.append(variant['measured_score'])
                self.assertIn('cost',variant)
                self.assertIn('measurement_scope',variant)
        self.assertIn(None,values);self.assertIn(0,values)
        catalog['modules'][0]['variants'][0]['version']='mutated'
        self.assertNotEqual(registry.catalog()['modules'][0]['variants'][0]['version'],'mutated')
        json.dumps(registry.catalog(),ensure_ascii=False,allow_nan=False)

    def test_feature_cache_reuses_shadow_key_and_versions_without_enabling_it(self):
        config = {registry.LOCALIZER_KEY: 'feature_cache'}
        selection = registry.selection(config)
        self.assertEqual(selection['localization_shadow'], 'feature_cache')
        self.assertEqual(registry.DEFAULTS[registry.LOCALIZER_KEY], 'off')
        module = next(item for item in registry.catalog()['modules'] if item['id'] == 'localization_shadow')
        variant = next(item for item in module['variants'] if item['value'] == 'feature_cache')
        self.assertEqual(variant['version'], 'aa-feature-cache-v1')
        self.assertEqual(module['mode'], 'shadow')
        self.assertEqual(module['reference_ids'], [])
        self.assertEqual(registry.catalog()['references'], [])
        frozen = registry.snapshot(config, scheme_id='autopilot_aa')
        row = next(item for item in frozen['modules'] if item['module_id'] == 'localization_shadow')
        self.assertEqual(row['effective'], 'feature_cache')
        original = registry.snapshot(config, scheme_id='autopilot_sift')
        self.assertTrue(all(item['effective'] == 'not_applicable' for item in original['modules']))

    def test_retired_global_altitude_key_cannot_change_selection_or_snapshot(self):
        base = registry.snapshot({}, scheme_id='autopilot_aa')
        for value in ('off', 'guarded', 'unknown', None, {}):
            with self.subTest(value=value):
                stale = {'AA平滑升降': value}
                self.assertEqual(registry.selection(stale), registry.selection({}))
                self.assertEqual(registry.snapshot(stale, scheme_id='autopilot_aa'), base)

    def test_snapshot_fingerprints_choices_and_records_actual_applicability(self):
        config=dict(registry.DEFAULTS,other=True)
        snapshot=registry.snapshot(config,scheme_id='autopilot_aa')
        before=deepcopy(config)
        same=registry.snapshot(dict(reversed(list(config.items()))),scheme_id='autopilot_aa')
        self.assertEqual(snapshot,same)
        self.assertEqual(config,before)
        intake=next(v for v in snapshot['modules'] if v['module_id']=='intake')
        self.assertEqual(intake['effective'],'not_applicable')
        changed=registry.snapshot(dict(config,**{registry.HOLD_KEY:'legacy'}),scheme_id='autopilot_aa')
        self.assertNotEqual(changed['config_fingerprint'],snapshot['config_fingerprint'])
        original=registry.snapshot(config,scheme_id='autopilot_sift')
        self.assertTrue(all(v['effective']=='not_applicable' for v in original['modules']))


if __name__=='__main__':
    unittest.main()
