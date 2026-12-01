"""固定目录的记录/Viewer接线；临时源和合成帧，不发送输入。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.map.discovery_journal import DiscoveryJournal
from src.map.fixed_sites import load_fixed_sites
from viewer.data import ViewerData


def source_document():
    return dict(schema=1,map_id='fixture',source=dict(url='https://example.org/catalog.json',
        sha256='a'*64,version='0.3.0',acquired_at='2026-11-10'),projection=dict(
        id='ap-map-8k-pixel-center-v1',width=8192,height=8192,formula='x=pixel_x-4096;y=4096-pixel_y'),
        coverage='source_snapshot_not_exhaustive',sites=[dict(site_id='egg:1',source_id=1,kind='egg',
            name='奇波蛋巢穴',position=[29.,0.],source_pixel=[4125.,4096.],source_world=[0.,0.,0.],
            icon='egg',category=[5,1])])


class FixedSiteIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        directory=self.root/'assets/map/fixed_sites'
        directory.mkdir(parents=True)
        self.catalog_file=directory/'fixture.json'
        self.catalog_file.write_text(json.dumps(source_document()),encoding='utf-8')
        (directory.parent/'fixture.json').write_text(json.dumps(dict(name='测试地图',
            boundary=[[-100,-100],[100,-100],[100,100],[-100,100]],world_size=[200,200])),encoding='utf-8')
        self.catalog=load_fixed_sites(self.root,'fixture')
        self.frame=np.zeros((1080,1920,3),np.uint8)
        self.run=self.root/'checkpoints/short_full_patrol/run'
        self.run.mkdir(parents=True)
        (self.run/'summary.json').write_text(json.dumps(dict(map_id='fixture',run_id='run')),encoding='utf-8')
        self.journal=DiscoveryJournal(detector=Mock(),sightings=None,egg_path=self.run/'eggs.json',
            map_id='fixture',units_per_meter=1.,radius_m=60.,report={'run_id':'run'},
            log=Mock(),ocr=Mock(),show_count=Mock(),boss_sites=[],fixed_catalog=self.catalog,
            clock=SimpleNamespace(perf_counter=lambda:100.,time=lambda:1000.))

    def record(self, **changes):
        values=dict(pose=(0.,0.),pose_error=1.,pose_verified=True,timestamp=1000.,
                    capture_timestamp=100.,run_id='run',route_id='202')
        values.update(changes)
        return self.journal.record_eggs([((144.5+30.*84.8/60.,123.),1.,1.)],self.frame,**values)

    def test_catalog_association_does_not_replace_measured_anchor_or_count(self):
        self.assertEqual(self.record(),1)
        record=self.journal.eggs[0]
        self.assertEqual(record['fixed_site_association']['status'],'associated')
        self.assertEqual(record['fixed_site_association']['catalog_position'],[29.,0.])
        self.assertAlmostEqual(record['coordinate_anchor']['position'][0],30.)
        self.assertEqual(record['observations'],1)
        self.journal.flush_eggs()
        view=ViewerData(self.root,create_baseline=False).all_eggs('fixture')
        self.assertEqual(view['count'],1)
        self.assertEqual(view['fixed_catalog']['status'],'ready')
        self.assertEqual(len(view['fixed_catalog']['egg_sites']),1)
        self.assertAlmostEqual(view['eggs'][0]['position'][0],30.)

    def test_unknown_world_and_stale_sources_do_not_get_catalog_position(self):
        for changes in ({'pose_verified':False},{'pose':None},{'world':True},{'capture_timestamp':99.}):
            self.journal.eggs=[]
            self.record(**changes)
            association=self.journal.eggs[0]['fixed_site_association']
            self.assertEqual(association['status'],'unlocated')
            self.assertNotIn('catalog_position',association)

    def test_catalog_reference_does_not_increment_discovery_count(self):
        view=ViewerData(self.root,create_baseline=False).all_eggs('fixture')
        self.assertEqual(view['count'],0)
        self.assertEqual(view['located_count'],0)
        self.assertEqual(len(view['fixed_catalog']['egg_sites']),1)

    def test_viewer_caches_until_map_rescan_and_invalid_catalog_is_explicit(self):
        viewer=ViewerData(self.root,create_baseline=False)
        with patch('src.map.fixed_sites.load_fixed_sites',wraps=load_fixed_sites) as load:
            viewer.all_eggs('fixture')
            viewer.all_eggs('fixture')
            self.assertEqual(load.call_count,1)
            self.catalog_file.write_text('{}',encoding='utf-8')
            viewer.reload_maps()
            payload=viewer.all_eggs('fixture')
            self.assertEqual(load.call_count,2)
        self.assertEqual(payload['fixed_catalog']['status'],'invalid')
        self.assertEqual(payload['fixed_catalog']['egg_sites'],[])
        self.assertEqual(payload['count'],0)


if __name__=='__main__':
    unittest.main()
