"""Regression for cached old index files after a deployment."""
import os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from fraudshield.api import create_app

class AssetRecovery(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.dist=Path(self.tmp.name)
        assets=self.dist/'assets';assets.mkdir()
        (self.dist/'index.html').write_text('<html><script type="module" src="/assets/index-modern01.js"></script><link rel="stylesheet" href="/assets/index-modern02.css"></html>')
        (assets/'index-modern01.js').write_text('console.log("current")')
        (assets/'index-modern02.css').write_text('body{color:black}')
        # Routes under test never access the model or storage.
        with patch.dict(os.environ, {'FRAUD_FRONTEND_DIR':str(self.dist)}):
            self.client=TestClient(create_app(store=object(),detector=object()))
        self.client.__enter__()
    def tearDown(self):
        self.client.__exit__(None,None,None)
        self.tmp.cleanup()
    def test_home_never_cached_across_releases(self):
        r=self.client.get('/')
        self.assertEqual(r.status_code,200)
        self.assertIn('no-store',r.headers['cache-control'])
        self.assertIn('no-store',r.headers['vercel-cdn-cache-control'])
        self.assertIn('/assets/index-modern01.js',r.text)
    def test_stale_entry_bundles_redirect_to_current(self):
        for stale,current in [('index-D36q-TIA.js','index-modern01.js'),('index-CIzIVoOw.css','index-modern02.css')]:
            r=self.client.get('/assets/'+stale,follow_redirects=False)
            self.assertEqual(r.status_code,307,r.text)
            self.assertEqual(r.headers['location'],'/assets/'+current)
            self.assertIn('no-store',r.headers['cache-control'])
            result=self.client.get('/assets/'+stale)
            self.assertEqual(result.status_code,200)
            self.assertIn('javascript' if stale.endswith('.js') else 'text/css',result.headers['content-type'])
    def test_current_bundle_serves_without_redirect(self):
        r=self.client.get('/assets/index-modern01.js',follow_redirects=False)
        self.assertEqual(r.status_code,200)
        self.assertIn('current',r.text)
    def test_unrelated_or_nested_assets_are_not_redirected(self):
        for path in ['/assets/unknown.png','/assets/sub/index-D36q-TIA.js','/assets/index-short.js','/api/index-D36q-TIA.js']:
            self.assertEqual(self.client.get(path,follow_redirects=False).status_code,404,path)
