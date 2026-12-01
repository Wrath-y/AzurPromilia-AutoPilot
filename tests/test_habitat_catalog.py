"""栖息地目录与头像只用临时目录，概率不归一化、个体不按站点硬合。"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.map.habitat_catalog import build_document, enrich_spawns, load_habitat_catalog
from viewer.map_icons import read_map_icon
from tests.test_site_binding_viewer import binding_record
from viewer.data import group_sightings, sighting_view
from src.map.site_binding import SiteBinder


def marker(identity, pet, probability, x=4100., group=1):
    return dict(id=identity, t=5, sub=3, x=x, y=4096., n=f'奇波{pet}', icon=f'tex_icon_pet_{pet}_1',
        extra=dict(petId=pet, petName=f'奇波{pet}', probability=probability, expandId=group,
                   timeType='all', timeLabel='全天', iconographyNum=pet))


class HabitatCatalogTests(unittest.TestCase):
    def document(self, rows=None):
        return build_document(rows or [marker(1, 1, 25), marker(2, 2, 75), marker(3, 3, 75)],
            map_id='felis', scene_id=101, source_sha256='a'*64)

    def test_multispecies_and_original_probabilities_are_not_normalized(self):
        doc = self.document()
        self.assertEqual(len(doc['habitats']), 1)
        habitat = doc['habitats'][0]
        self.assertEqual(len(habitat['species']), 3)
        self.assertEqual(sum(s['probability_percent'] for s in habitat['species']), 175)
        self.assertEqual(habitat['max_population'], 3)
        self.assertEqual(habitat['site_ids'], ['ap-map:101:1', 'ap-map:101:2', 'ap-map:101:3'])
        doc = self.document([marker(i, i, None) for i in range(1, 6)])
        self.assertEqual(len(doc['habitats'][0]['species']), 5)
        self.assertTrue(all(s['probability_percent'] is None for s in doc['habitats'][0]['species']))

    def test_locations_and_groups_do_not_merge(self):
        doc = self.document([marker(1, 1, 50), marker(2, 2, 50, x=4100.1), marker(3, 3, 50, group=2)])
        self.assertEqual(len(doc['habitats']), 3)
        self.assertEqual(enrich_spawns([dict(point_id='old', x=4., y=0., name='旧')], dict(status='ready', **doc))[0]['habitat_status'], 'ambiguous')

    def test_loader_and_enrichment_preserve_navigation_point(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(load_habitat_catalog(root, 'felis')['status'], 'missing')
            path = root/'assets/map/habitats/felis.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(self.document()), encoding='utf-8')
            catalog = load_habitat_catalog(root, 'felis')
            self.assertEqual(catalog['status'], 'ready')
            point = dict(point_id='old', x=4., y=0., name='旧名', category='原分类')
            enriched = enrich_spawns([point], catalog)[0]
            self.assertEqual({key: enriched[key] for key in point}, point)
            self.assertEqual(len(enriched['habitat']['species']), 3)
            bad = self.document(); bad['habitats'][0]['species'][0]['probability_percent'] = 101
            path.write_text(json.dumps(bad), encoding='utf-8')
            self.assertEqual(load_habitat_catalog(root, 'felis')['status'], 'invalid')

    def test_avatar_whitelist_hash_and_missing_resources(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp); directory = root/'assets/map/portraits'; directory.mkdir(parents=True)
            raw = b'\x89PNG\r\n\x1a\nsynthetic'
            (directory/'egg.png').write_bytes(raw)
            doc = dict(schema=1, assets=dict(egg=dict(path='egg.png', bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())))
            (directory/'manifest.json').write_text(json.dumps(doc), encoding='utf-8')
            self.assertEqual(read_map_icon(root, 'egg'), (raw, 'image/png'))
            self.assertIsNone(read_map_icon(root, '../egg'))
            self.assertIsNone(read_map_icon(root, 'special'))
            (directory/'egg.png').write_bytes(raw+b'changed')
            self.assertIsNone(read_map_icon(root, 'egg'))

    def test_icon_endpoint_requires_token_and_preserves_host_check(self):
        from fastapi.testclient import TestClient
        from skibo.server.app import create_app
        from unittest.mock import patch
        from types import SimpleNamespace
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = create_app(SimpleNamespace(), root, token='test-token', readonly=True)
            client = TestClient(app, base_url='http://127.0.0.1')
            self.assertEqual(client.get('/api/map-icons/egg').status_code, 401)
            headers = {'X-Kibo-Token': 'test-token'}
            with patch.object(app.state.api, 'map_icon', return_value=(b'png', 'image/png')):
                result = client.get('/api/map-icons/egg', headers=headers)
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.headers['cache-control'], 'no-store')
                self.assertEqual(client.get('/api/map-icons/egg', headers={**headers, 'Host': 'evil.example'}).status_code, 403)

    def test_same_habitat_special_individuals_are_not_collapsed(self):
        records = [binding_record(label='special', run='one'), binding_record(label='special', run='two')]
        views = [sighting_view(row, row['run_id'], i, 'fixture', 1.) for i, row in enumerate(records)]
        self.assertEqual(len(group_sightings(views)), 2)
        second = deepcopy(records[0]); second['id'] = 'second-individual'
        views = [sighting_view(row, row['run_id'], i, 'fixture', 1.) for i, row in enumerate((records[0], second))]
        self.assertEqual(len(group_sightings(views)), 2)

    def test_same_position_species_rows_are_one_site_but_eggs_stay_distinct(self):
        catalog = dict(status='ok', map_id='fixture', fingerprint='a'*64,
            habitats=[dict(site_id='h1', kind='habitat', position=[29., 0.]),
                      dict(site_id='h2', kind='habitat', position=[29., 0.])],
            eggs=[dict(site_id='e1', kind='egg', position=[29., 0.]),
                  dict(site_id='e2', kind='egg', position=[29.1, 0.])])
        binder = SiteBinder(catalog, (), map_id='fixture', units_per_meter=1.)
        self.assertEqual(len(binder.sites['special']), 1)
        self.assertEqual(len(binder.sites['egg']), 2)


if __name__ == '__main__':
    unittest.main()
