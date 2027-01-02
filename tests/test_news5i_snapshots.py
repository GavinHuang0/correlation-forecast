"""Offline fixtures for public archive matching."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import pandas as pd
from scripts import news5i_snapshots as study


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.row=SimpleNamespace(article_url='https://www.fool.com/post?track=1',host='www.fool.com',
                                 half='2024H2',publication=pd.Timestamp('2024-10-09T10:00:00Z'),
                                 cutoff=pd.Timestamp('2024-10-09T13:00:00Z'),
                                 headline='ABC News',description='A short description')

    def test_queries(self):
        self.assertEqual(study.base_url(self.row.article_url),'https://www.fool.com/post')
        for url in ['http://www.fool.com/post','https://www.fool.com.invalid/post','https://a@www.fool.com/']:
            with self.assertRaises(ValueError):
                study.base_url(url)

    @patch.object(study,'fetch')
    def test_boundaries(self,fetch):
        for hhmmss,expected in [('095959',0),('100000',1),('125959',1),('130000',0)]:
            closest={'available':True,'status':'200','timestamp':'20241009'+hhmmss}
            fetch.return_value={'status':'200','text':json.dumps({'archived_snapshots':{'closest':closest}})}
            self.assertEqual(study.review('wayback',self.row,False)['in_window'],expected)
        self.assertIn('timestamp=20241009125959',fetch.call_args.args[0])
        fetch.return_value={'status':'200','text':json.dumps({'error':{'message':'timeout'}})}
        self.assertEqual(study.review('wayback',self.row,False)['status'],'api_error')

    @patch.object(study,'fetch')
    def test_replay(self,fetch):
        d={'status':'200','text':'<title>ABC News</title> A short description',
           'url':'https://web.archive.org/web/20241009100000id_/https://www.fool.com/post',
           'memento':'Wed, 09 Oct 2024 10:00:00 GMT'}
        fetch.return_value=d
        out=study.check_replay(self.row,self.row.publication,False)
        self.assertEqual((out['exact'],out['headline'],out['description']),(1,1,1))
        d['memento']='Wed, 09 Oct 2024 10:00:01 GMT'
        self.assertEqual(study.check_replay(self.row,self.row.publication,False)['exact'],0)

    def test_missing_zone_or_ambiguous(self):
        self.assertEqual(study.metadata('"dateModified":"2025-10-01T09:00:00"', 'dateModified'),'')
        line='"dateModified":"2025-10-01T09:00:00-04:00"'
        self.assertEqual(study.metadata(line,'dateModified'),'2025-10-01T13:00:00+00:00')
        self.assertEqual(study.metadata(line+line.replace('09:','08:'),'dateModified'),'')
