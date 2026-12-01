"""项目许可原文与通知校验，不访问外部服务或声明发布通过。"""
from pathlib import Path
import unittest

from tools.verify_project_licenses import verify

ROOT=Path(__file__).resolve().parents[1]


class ProjectLicenseTests(unittest.TestCase):
    def test_official_text_metadata_and_collected_notices_match(self):
        result=verify(ROOT)
        self.assertTrue(result['ok'],result['errors'])
        self.assertFalse(result['release_ready'])
        self.assertEqual(result['packages'],135)
        self.assertGreaterEqual(result['verified_license_files'],170)
        self.assertEqual(result['additional_unindexed_texts'],[])
        self.assertEqual({row['name'] for row in result['pending']},{'proxy_tools','react-remove-scroll-bar'})

    def test_notices_match_current_components(self):
        import json
        from tools.audit_public_source import inspect
        manifest=json.loads((ROOT/'LICENSES/collection-manifest.json').read_text(encoding='utf-8'))
        listed={row['path'] for row in manifest['files']}
        self.assertEqual(len(listed),190)
        for row in manifest['packages']+manifest['native_components']:
            self.assertTrue(set(row['files'])<=listed)
        readme=(ROOT/'README.md').read_text(encoding='utf-8')
        self.assertIn('[NOTICE](NOTICE)',readme)
        self.assertIn('LICENSES/README.md',readme)
        candidate={row['path'] for row in inspect(ROOT)['files']}
        self.assertTrue({'LICENSES/'+path for path in listed}<=candidate)
        self.assertTrue({'LICENSE','NOTICE','LICENSE_SCOPE.md'}<=candidate)
        self.assertFalse(verify(ROOT)['release_ready'])

    def test_historical_proxy_notice_does_not_resolve_conflicting_metadata(self):
        import hashlib
        import json
        manifest=json.loads((ROOT/'LICENSES/collection-manifest.json').read_text(encoding='utf-8'))
        package=next(row for row in manifest['packages'] if row['name']=='proxy_tools')
        self.assertEqual(package['version'],'0.1.0')
        self.assertEqual(package['license'],'MIT')
        self.assertEqual(package['license_expression'],'NOASSERTION')
        notice=(ROOT/'LICENSES'/package['files'][0]).read_bytes()
        self.assertEqual(hashlib.sha256(notice).hexdigest(),
                         'a428fb8a2e762af3eb0a6edbbb88e9b42ccfee80fd9b423958bcacf9b9abbfe4')
        self.assertIn(b'<COPYRIGHT HOLDER>',notice)
        self.assertIn(b'DAMAGE.OTHERWISE',notice)
        self.assertIn('proxy_tools',{row['name'] for row in manifest['pending']})
        later=next(row for row in manifest['packages'] if row['name']=='react-remove-scroll-bar')
        self.assertEqual(later['files'],[])
        self.assertFalse(manifest['redistribution_approved'])

    def test_native_notices_keep_version_identity_and_unapproved_scope(self):
        import hashlib
        import json
        manifest=json.loads((ROOT/'LICENSES/collection-manifest.json').read_text(encoding='utf-8'))
        components={row['name']:row for row in manifest['native_components']}
        self.assertEqual(len(components),6)
        self.assertTrue(all(row['redistribution_approved'] is False for row in components.values()))
        self.assertEqual(components['CPython']['version'],'3.12.10')
        sdk=components['Microsoft.Web.WebView2 SDK']
        self.assertEqual(sdk['version'],'1.0.3856.49')
        self.assertEqual(len(sdk['archive_binary_matches']),5)
        self.assertTrue(all(row['artifact_manifest_matches'] and row['nuget_members']
                            for row in sdk['archive_binary_matches']))
        expected={
            'native/cpython-3.12.10/LICENSE.txt':'e502c6b880ff58d614901495a9009c136539cd0b1e2a2abb8fc00b934c203419',
            'native/microsoft-web-webview2-1.0.3856.49/LICENSE.txt':'0af8f1b807512aae39c2ac1aa4d0cae65cabecb6fd554b8439a5162a0d6eca55',
            'native/microsoft-web-webview2-1.0.3856.49/NOTICE.txt':'106423785c5b7eba0a8e61d1837f2132e9c828e20ad530f565d981c1df60dd90',
            'native/openssl-3.0.16/LICENSE.txt':'7d5450cb2d142651b8afa315b5f238efc805dad827d91ba367d8516bc9d49e7a',
            'native/openssl-3.0.16/AUTHORS.md':'5076ca441daef7fb35e904c2ac070880c7b3d58300a5a6aecac41e8f525f4412',
        }
        for relative,digest in expected.items():
            with self.subTest(path=relative):
                self.assertEqual(hashlib.sha256((ROOT/'LICENSES'/relative).read_bytes()).hexdigest(),digest)
        result=verify(ROOT)
        self.assertTrue(result['ok'],result['errors'])
        self.assertEqual(result['native_component_families'],6)
        self.assertFalse(result['release_ready'])

    def test_native_evidence_rejects_unlisted_notices_or_approval(self):
        import copy
        import json
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            shutil.copytree(ROOT/'LICENSES',root/'LICENSES')
            for name in ('LICENSE','NOTICE','LICENSE_SCOPE.md','pyproject.toml','uv.lock',
                         'frontend/package.json','frontend/package-lock.json'):
                target=root/name
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(ROOT/name,target)
            path=root/'LICENSES/collection-manifest.json'
            original=json.loads(path.read_text(encoding='utf-8'))
            for field,value in (('files',['unlisted-notice.txt']),('redistribution_approved',True)):
                with self.subTest(field=field):
                    changed=copy.deepcopy(original)
                    changed['native_components'][0][field]=value
                    path.write_text(json.dumps(changed),encoding='utf-8')
                    result=verify(root)
                    self.assertFalse(result['ok'])
                    self.assertFalse(result['release_ready'])

    def test_build_and_copy_keep_project_licenses(self):
        from tools.build_desktop import REQUIRED_INPUTS
        from tools.export_development_copy import ROOT_FILES,SOURCE_DIRS
        for name in ('LICENSE','NOTICE','LICENSE_SCOPE.md'):
            self.assertIn(name,REQUIRED_INPUTS)
            self.assertIn(name,ROOT_FILES)
        self.assertIn('LICENSES',SOURCE_DIRS)
        spec=(ROOT/'packaging/desktop.spec').read_text(encoding='utf-8')
        self.assertIn("str(root / 'LICENSES')",spec)

    def test_no_fake_repository_or_release_approval(self):
        import json
        self.assertEqual(json.loads((ROOT/'release-policy.json').read_text(encoding='utf-8'))['commercial_status'],'unapproved')
        product=(ROOT/'frontend/src/lib/product.ts').read_text(encoding='utf-8')
        self.assertIn("PRODUCT_REPOSITORY = ''",product)
        ignore=(ROOT/'.gitignore').read_text(encoding='utf-8')
        for name in ('private-resources/','token.txt','.env','frontend/dist/','node_modules/'):
            self.assertIn(name,ignore)


if __name__=='__main__':unittest.main()
