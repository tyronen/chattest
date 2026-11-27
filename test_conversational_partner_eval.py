import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.parse import quote

import conversational_partner_eval as app


class ConversationEvalTests(unittest.TestCase):
    def test_only_judge_receives_saved_text_and_rubric(self):
        verdict = {'pass': True, 'score': 0.8, 'reason': 'Develops the thought.'}
        response = {'choices': [{'message': {'content': json.dumps(verdict)}}]}
        with patch.object(app, 'urlopen', return_value=io.BytesIO(json.dumps(response).encode())) as call:
            self.assertEqual(app.evaluate('user prompt', 'saved answer', 'key', 10), verdict)
        payload = json.loads(call.call_args.args[0].data)
        self.assertEqual(payload['model'], 'meta/muse-wonder')
        self.assertIn(app.RUBRIC, payload['messages'][0]['content'])
        self.assertEqual(json.loads(payload['messages'][1]['content']),
                         {'prompt': 'user prompt', 'output': 'saved answer'})
        self.assertEqual(payload['response_format']['type'], 'json_schema')

    def test_verdict_validation(self):
        for verdict in (
            {'pass': 'false', 'score': 0.8, 'reason': 'bad'},
            {'pass': True, 'score': True, 'reason': 'bad'},
            {'pass': True, 'score': 1.5, 'reason': 'bad'},
            {'pass': True, 'score': float('nan'), 'reason': 'bad'},
            {'pass': True, 'score': 0.8},
        ):
            response = {'choices': [{'message': {'content': json.dumps(verdict)}}]}
            with self.subTest(verdict=verdict), patch.object(
                app, 'urlopen', return_value=io.BytesIO(json.dumps(response).encode())
            ), self.assertRaises(ValueError):
                app.evaluate('prompt', 'answer', 'key', 10)

    def test_judge_usage_and_generation_are_preserved(self):
        verdict = {'pass': True, 'score': 0.8, 'reason': 'Good'}
        response = {'id': 'judge-generation', 'usage': {'cost': 0.012},
                    'choices': [{'message': {'content': json.dumps(verdict)}}]}
        with patch.object(app, 'urlopen', return_value=io.BytesIO(json.dumps(response).encode())):
            result = app.evaluate('prompt', 'answer', 'key', 10)
        self.assertEqual(result['usage']['cost'], 0.012)
        self.assertEqual(result['generation_id'], 'judge-generation')

    def test_threshold_requires_both_pass_and_score(self):
        entry = {'topic': 'topic', 'prompt': 'prompt'}
        model = '~vendor/model'
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'topic').mkdir()
            (root / 'topic' / (quote(model, safe='') + '.md')).write_text(' saved answer \n')
            for passed, score, expected in ((True, 0.6, 'pass'), (True, 0.59, 'fail'),
                                            (False, 0.9, 'fail')):
                with patch.object(app, 'evaluate', return_value={
                    'pass': passed, 'score': score, 'reason': 'reason'
                }) as judge:
                    result = app.grade_case(model, entry, root, 'key', 10)
                    self.assertEqual(result['status'], expected)
                    judge.assert_called_once_with('prompt', 'saved answer', 'key', 10)

    def test_missing_and_empty_responses_make_no_calls(self):
        entry = {'topic': 'topic', 'prompt': 'prompt'}
        with tempfile.TemporaryDirectory() as folder, patch.object(app, 'evaluate') as judge:
            root = Path(folder)
            self.assertEqual(app.grade_case('model', entry, root, 'key', 10)['status'], 'skip')
            (root / 'topic').mkdir()
            (root / 'topic' / 'model.md').write_text(' \n')
            self.assertEqual(app.grade_case('model', entry, root, 'key', 10)['status'], 'error')
            judge.assert_not_called()

    def test_batches_execute_concurrently_and_continue_after_errors(self):
        cases = [{'topic': str(i), 'prompt': str(i)} for i in range(4)]
        barrier = threading.Barrier(3)

        def fake_grade(model, entry, *args):
            if entry['topic'] != '3':
                barrier.wait(timeout=5)
            return {'topic': entry['topic'], 'status': 'error' if entry['topic'] == '0' else 'pass'}

        with patch.object(app, 'CASES', cases), patch.object(app, 'grade_case', side_effect=fake_grade):
            results = app.grade_model('model', Path('unused'), 'key', 10)
        self.assertEqual([r['topic'] for r in results], ['0', '1', '2', '3'])
        self.assertEqual([r['status'] for r in results], ['error', 'pass', 'pass', 'pass'])


if __name__ == '__main__':
    unittest.main()
