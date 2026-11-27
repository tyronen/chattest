import contextlib
import csv
import io
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import run_evaluation as app

WONDER = 'meta/muse-wonder'


class EvaluationTests(unittest.TestCase):
    def test_reads_h1_message_bodies(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'user-messages.md'
            path.write_text('# First ##\n\nLine with spaces  \n```md\n# In code\n```\n\n# Second\n\n## Detail\n')
            self.assertEqual(app.read_cases(path), [
                app.Case('First', 'Line with spaces  \n```md\n# In code\n```'),
                app.Case('Second', '## Detail'),
            ])
            path.write_text('# Same\nOne\n# Same\nTwo\n')
            with self.assertRaisesRegex(ValueError, 'repeated'):
                app.read_cases(path)

    def test_selects_lowest_reasoning_for_each_catalog_shape(self):
        for metadata, expected in (
            ({'supported_efforts': ['max', 'low', 'none']}, ('none', {'effort': 'none'})),
            ({'mandatory': True, 'supported_efforts': ['max', 'low', 'none']}, ('low', {'effort': 'low'})),
            ({'mandatory': True, 'supported_efforts': None}, ('minimal', {'effort': 'minimal'})),
            ({'mandatory': False}, ('off', {'enabled': False})),
            ({'mandatory': False, 'supports_max_tokens': True}, ('none', {'enabled': False})),
            ({'mandatory': True, 'supports_max_tokens': True}, ('minimal', {'effort': 'minimal'})),
            ({'mandatory': True}, ('provider-default (effort unavailable)', None)),
        ):
            with self.subTest(metadata=metadata):
                row = {'reasoning': metadata}
                self.assertEqual(app.reasoning_setting(row, 'lowest'), expected)
                self.assertEqual(app.reasoning_setting(row, 'default'), ('provider-default', None))
        self.assertEqual(app.reasoning_setting({}, 'lowest'), ('fixed (no reasoning control)', None))
        disabled = app.response_key('model', 'system', 'prompt', {'enabled': False})
        self.assertEqual(disabled, app.response_key('model', 'system', 'prompt', {'effort': 'none'}))
        self.assertNotEqual(disabled, app.response_key('model', 'system', 'prompt', None))

    def test_binary_models_have_a_documented_on_or_off_default(self):
        for version in ('xiaomi/mimo-v2.6-flash-20260921', 'xiaomi/mimo-v2.6-pro-20260921'):
            row = {'canonical_slug': version, 'reasoning': {'mandatory': False}}
            self.assertEqual(app.provider_default_reasoning(row), ('on', 'vendor-default'))
            self.assertEqual(app.reasoning_setting(row, 'lowest'), ('off', {'enabled': False}))
        catalog_default = {'reasoning': {'mandatory': False, 'default_enabled': False}}
        self.assertEqual(app.provider_default_reasoning(catalog_default), ('off', 'catalog-default'))
        budget_default = {'reasoning': {'mandatory': False, 'default_enabled': True, 'supports_max_tokens': True}}
        self.assertEqual(app.provider_default_reasoning(budget_default), ('on (default budget)', 'catalog-default'))

    def test_generation_request_contains_both_prompts_hosted_tools_and_reasoning(self):
        model = app.Model('~a/latest', 'a/model', 'a/model-v1', 'low', {'effort': 'low'})
        trial = app.Trial(model, app.Case('Title', 'User'), 'test-key')
        response = {'model': 'a/model', 'choices': [{'message': {'content': 'Answer'}}]}
        with patch.object(app, 'urlopen', return_value=io.BytesIO(json.dumps(response).encode())) as call:
            result = app.generate(trial, 'System', 'secret', 30)
        payload = json.loads(call.call_args.args[0].data)
        self.assertEqual(payload['model'], 'a/model')
        self.assertEqual(payload['messages'], [{'role': 'system', 'content': 'System'},
                                              {'role': 'user', 'content': 'User'}])
        self.assertEqual(payload['tools'], [{'type': 'openrouter:web_search'}, {'type': 'openrouter:datetime'},
                                            {'type': 'openrouter:web_fetch'}])
        self.assertEqual(payload['reasoning'], {'effort': 'low'})
        self.assertEqual(payload['provider'], {'require_parameters': True})
        self.assertEqual(result['raw'], response)
        self.assertGreaterEqual(result['latency_seconds'], 0)

    def test_judge_receives_only_answer_prompt_and_rubric(self):
        judge = app.Judge(WONDER, WONDER, 'meta/muse-wonder-v1', 'medium')
        verdict = {'pass': True, 'score': 0.8, 'reason': 'Develops the thought.'}
        response = {'model': WONDER, 'id': 'judge-generation', 'usage': {'cost': 0.012},
                    'choices': [{'message': {'content': json.dumps(verdict)}}]}
        with patch.object(app, 'urlopen', return_value=io.BytesIO(json.dumps(response).encode())) as call:
            result = app.evaluate('user prompt', 'saved answer', judge, 'key', 10)
        payload = json.loads(call.call_args.args[0].data)
        self.assertEqual(payload['model'], WONDER)
        self.assertIn(app.RUBRIC, payload['messages'][0]['content'])
        self.assertEqual(json.loads(payload['messages'][1]['content']),
                         {'prompt': 'user prompt', 'output': 'saved answer'})
        self.assertEqual(payload['response_format']['type'], 'json_schema')
        self.assertEqual(payload['reasoning'], {'effort': 'medium'})
        self.assertEqual(result, dict(verdict, generation_id='judge-generation', usage={'cost': 0.012}))

    def test_invalid_responses_and_verdicts(self):
        for response in ({'error': {'message': 'Failed'}}, {'choices': []},
                         {'choices': [{'message': {'content': None}}]}):
            with self.assertRaises(ValueError):
                app.answer_text(response)
        verdicts = [
            {'pass': 'false', 'score': 0.8, 'reason': 'bad'},
            {'pass': True, 'score': True, 'reason': 'bad'},
            {'pass': True, 'score': 1.5, 'reason': 'bad'},
            {'pass': True, 'score': float('nan'), 'reason': 'bad'},
            {'pass': True, 'score': 0.8},
        ]
        for verdict in verdicts:
            with self.subTest(verdict=verdict), self.assertRaises(ValueError):
                app.validate_verdict(verdict)

    def test_concurrent_requests_and_failure_isolation(self):
        barrier = threading.Barrier(3)

        def query(model):
            barrier.wait(timeout=5)
            if model == 'bad/model':
                raise RuntimeError('provider failed, key=secret')
            return model

        self.assertEqual(app.run_missing(['a/b', 'a%2Fb', 'bad/model'], query, 3, 'secret'), {
            'a/b': ('a/b', None), 'a%2Fb': ('a%2Fb', None),
            'bad/model': (None, 'provider failed, key=[REDACTED]'),
        })

    def test_reuses_provider_default_answer_and_verdict_when_judge_effort_changes(self):
        catalog = app.model_catalog({'data': [
            {'id': 'lab/model', 'canonical_slug': 'lab/model-v1',
             'reasoning': {'mandatory': True, 'supported_efforts': ['high', 'low'], 'default_effort': 'low'}},
            {'id': WONDER, 'reasoning': {'default_effort': 'medium', 'supported_efforts': ['medium', 'minimal']}},
        ]})
        case = app.Case('Case', 'Prompt')
        model = app.resolve_model(catalog, 'lab/model', 'lowest')
        judge = app.resolve_judge(catalog, WONDER, {})
        self.assertEqual(judge.effort, 'minimal')
        default_key = app.response_key(model.version, 'System', case.prompt, None)
        lowest_key = app.response_key(model.version, 'System', case.prompt, {'effort': 'low'})
        response = {'answer': 'Saved answer', 'raw': {}, 'model_version': model.version,
                    'reasoning': None, 'reasoning_label': 'provider-default', 'latency_seconds': None}
        verdict = {'pass': True, 'score': 0.8, 'reason': 'Saved verdict'}
        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(app, 'generate') as generate, patch.object(app, 'evaluate') as evaluate:
            root = Path(folder)
            output = root / 'evaluation-results'
            legacy_trial = app.Trial(model, case, default_key)
            current_trial = app.Trial(model, case, lowest_key)
            answer_path = app.response_path(root, default_key)
            legacy_path = app.legacy_verdict_path(output, legacy_trial, response, judge, None)
            app.write_json(answer_path, response)
            app.write_json(legacy_path, verdict)
            (_, rows), = app.run_evaluation(root, [current_trial], [judge], 'System', 'key', 10, 1)
            self.assertTrue(rows[0]['response_cached'] and rows[0]['verdict_cached'])
            self.assertEqual(rows[0]['reasoning_level'], 'low')
            self.assertEqual(rows[0]['reasoning_source'], 'catalog-default')
            self.assertEqual(rows[0]['judge_reasoning'], 'medium')
            self.assertEqual(rows[0]['judge_reasoning_source'], 'provider-default')
            self.assertIsNone(rows[0]['reasoning'])
            self.assertEqual(root / rows[0]['response_file'], answer_path)
            canonical = app.verdict_path(output, legacy_trial, response, judge)
            self.assertEqual(root / rows[0]['verdict_file'], canonical)
            self.assertEqual(app.read_cache(canonical)['score'], verdict['score'])
            self.assertEqual(app.read_cache(legacy_path), verdict)
            generate.assert_not_called()
            evaluate.assert_not_called()

    def test_reasoning_tokens_disqualify_an_assumed_off_default(self):
        model = app.Model('lab/model', 'lab/model', 'lab/model', 'off', {'enabled': False}, 'off')
        case = app.Case('Case', 'Prompt')
        default_key = app.response_key(model.version, 'System', case.prompt, None)
        lowest_key = app.response_key(model.version, 'System', case.prompt, model.reasoning)
        response = {'raw': {'usage': {'completion_tokens_details': {'reasoning_tokens': 3}}},
                    'reasoning': None, 'reasoning_label': 'provider-default'}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            app.write_json(app.response_path(root, default_key), response)
            trial = app.Trial(model, case, lowest_key)
            self.assertEqual(app.matching_response(root, trial, 'System'), (lowest_key, None))
            self.assertEqual(app.reported_reasoning(response, model),
                             ('enabled (effort unspecified)', 'response-usage'))
            response['raw']['usage']['completion_tokens_details']['reasoning_tokens'] = 0
            app.write_json(app.response_path(root, default_key), response)
            self.assertEqual(app.matching_response(root, trial, 'System'), (default_key, response))
            self.assertEqual(app.reported_reasoning(response, model), ('off', 'catalog-default'))

    def test_cached_candidates_and_wonder_with_new_codex_and_kimi_reports(self):
        kimi = 'moonshotai/kimi-k3.1-pro'
        catalog = {'data': [
            {'id': 'lab/model', 'canonical_slug': 'lab/model-v1'},
            {'id': WONDER, 'canonical_slug': 'meta/muse-wonder-v1',
             'reasoning': {'default_effort': 'medium', 'supported_efforts': ['medium', 'minimal']}},
            {'id': kimi, 'reasoning': {'default_effort': 'max', 'supported_efforts': ['max', 'none']}},
        ]}
        calls = []
        catalog_lookups = []
        codex_version = 'codex-cli 1.0'
        codex_levels = ['medium', 'low']
        kimi_reason = 'Kimi said "no", with details.\nA | B'

        def api(url, key, timeout, payload=None):
            if url.endswith('/models'):
                return catalog
            self.assertEqual(payload['model'], kimi)
            self.assertEqual(payload['reasoning'], {'effort': 'none'})
            calls.append('kimi')
            verdict = json.dumps({'pass': False, 'score': 0.30, 'reason': kimi_reason})
            return {'model': kimi, 'choices': [{'message': {'content': verdict}}], 'usage': {'cost': 0.004}}

        def codex(command, **kwargs):
            self.assertNotIn('OPENROUTER_API_KEY', kwargs['env'])
            self.assertNotIn('OPENAI_API_KEY', kwargs['env'])
            self.assertNotIn('CODEX_API_KEY', kwargs['env'])
            if command == ['codex', '--version']:
                return subprocess.CompletedProcess(command, 0, codex_version, '')
            if command[1] == 'debug':
                self.assertEqual(command, ['codex', 'debug', 'models', '--bundled'])
                catalog_lookups.append(codex_version)
                metadata = {'models': [{'slug': 'gpt-6.2-sol',
                                        'supported_reasoning_levels': [{'effort': effort} for effort in codex_levels]}]}
                return subprocess.CompletedProcess(command, 0, json.dumps(metadata), '')
            if command[1] == 'login':
                self.assertEqual(command, ['codex', 'login', 'status'])
                calls.append('login')
                return subprocess.CompletedProcess(command, 0, 'Logged in using ChatGPT', '')
            self.assertEqual(command[command.index('--model') + 1], 'gpt-6.2-sol')
            self.assertIn('model_reasoning_effort="low"', command)
            self.assertIn('read-only', command)
            self.assertIn(app.RUBRIC, kwargs['input'])
            self.assertIn('"output": "Cached answer"', kwargs['input'])
            schema = Path(command[command.index('--output-schema') + 1])
            self.assertEqual(json.loads(schema.read_text()), app.VERDICT_SCHEMA)
            final = Path(command[command.index('--output-last-message') + 1])
            final.write_text(json.dumps({'pass': True, 'score': 0.60, 'reason': 'Sol verdict'}))
            calls.append('sol')
            events = json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 100, 'output_tokens': 20}})
            return subprocess.CompletedProcess(command, 0, events + '\n', '')

        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                patch.dict(os.environ, OPENROUTER_API_KEY='router-key', OPENAI_API_KEY='api-key', CODEX_API_KEY='codex-key'), \
                patch.object(app, 'api_json', side_effect=api), patch.object(app.subprocess, 'run', side_effect=codex):
            root = Path(folder)
            output = root / 'evaluation-results'
            (root / 'models.txt').write_text('lab/model\n')
            (root / 'system-prompt.md').write_text('System')
            (root / 'user-messages.md').write_text('# Case\nPrompt\n')
            (root / 'judges.txt').write_text(f'# Panel\ngpt-6.2-sol\n\n{WONDER}\n{kimi}\n')
            models = app.model_catalog(catalog)
            model = app.resolve_model(models, 'lab/model', 'lowest')
            judge = app.resolve_judge(models, WONDER, {})
            response_key = app.response_key(model.version, 'System', 'Prompt', None)
            trial = app.Trial(model, app.Case('Case', 'Prompt'), response_key)
            response = {'answer': 'Cached answer', 'raw': {'usage': {'cost': 0.012}},
                        'reasoning': None, 'reasoning_label': model.reasoning_label, 'latency_seconds': 1.2}
            legacy = app.legacy_verdict_path(output, trial, response, judge, None)
            app.write_json(app.response_path(root, response_key), response)
            app.write_json(legacy, {'pass': True, 'score': 0.90, 'reason': 'Wonder verdict', 'usage': {'cost': 0.02}})

            self.assertEqual(app.main(['--dry-run'], root), 0)
            self.assertEqual(calls, [])
            metadata_cache = output / '.codex-efforts.json'
            self.assertFalse(metadata_cache.exists())
            self.assertEqual(app.main([], root), 0)
            self.assertEqual(calls, ['login', 'sol', 'kimi'])
            self.assertEqual(json.loads(metadata_cache.read_text())['efforts'], {'gpt-6.2-sol': ['medium', 'low']})
            for prefix, backend, effort, used, cached, status, score, reason in (
                ('gpt-6.2-sol-low', 'codex', 'low', 'low', False, 'pass', '0.600', 'Sol verdict'),
                ('meta-muse-wonder-minimal', 'openrouter', 'minimal', 'medium', True,
                 'pass', '0.900', 'Wonder verdict'),
                ('moonshotai-kimi-k3.1-pro-none', 'openrouter', 'none', 'none', False,
                 'fail', '0.300', kimi_reason),
            ):
                result = json.loads((output / f'results-{prefix}.json').read_text())
                self.assertEqual(result['candidate_reasoning_mode'], 'lowest')
                self.assertEqual(result['judge_reasoning'], effort)
                self.assertEqual(result['judge_reasoning_used'], [used])
                self.assertEqual(result['results'][0]['judge_reasoning'], used)
                self.assertEqual(result['judge_backend'], backend)
                self.assertEqual(result['results'][0]['verdict_cached'], cached)
                self.assertTrue(result['results'][0]['response_cached'])
                self.assertFalse((output / f'results-{prefix}.md').exists())
                with (output / f'results-{prefix}.csv').open(encoding='utf-8', newline='') as file:
                    self.assertEqual(list(csv.reader(file)), [
                        ['Model', 'Candidate reasoning', 'Message', 'Judge reasoning',
                         'Result', 'Score', 'Latency (s)', 'Reason'],
                        ['lab/model', 'fixed (no reasoning control)', 'Case', used, status, score, '1.200', reason],
                    ])
            with (output / 'results.csv').open(newline='') as file:
                self.assertEqual(list(csv.reader(file)), [
                    ['model version', 'candidate reasoning', 'muse-wonder-medium pass', 'gpt-6.2-sol pass',
                     'kimi-k3.1-pro pass', 'mean pass', 'muse-wonder-medium score', 'gpt-6.2-sol score',
                     'kimi-k3.1-pro score', 'mean score'],
                    ['lab/model-v1', 'fixed (no reasoning control)', '1', '1', '0', '0.667',
                     '0.900', '0.600', '0.300', '0.600'],
                ])
            calls.clear()
            self.assertEqual(app.main([], root), 0)
            self.assertEqual(calls, [])
            self.assertEqual(catalog_lookups, ['codex-cli 1.0', 'codex-cli 1.0'])
            codex_version = 'codex-cli 1.1'
            codex_levels = ['medium']
            self.assertEqual(app.main([], root), 0)
            self.assertEqual(calls, [])
            self.assertEqual(catalog_lookups[-1], 'codex-cli 1.1')
            self.assertEqual(json.loads(metadata_cache.read_text())['efforts'], {'gpt-6.2-sol': ['medium']})
            report = json.loads((output / 'results-gpt-6.2-sol-medium.json').read_text())
            self.assertEqual(report['judge_reasoning_used'], ['low'])

    def test_cli_cache_tracks_answer_reasoning_version_and_judge_independently(self):
        catalog = {'data': [
            {'id': '~lab/latest', 'alias_target': {'slug': 'lab/first'}},
            {'id': 'lab/first', 'canonical_slug': 'lab/first-v1',
             'reasoning': {'mandatory': True, 'supported_efforts': ['high', 'low']}},
            {'id': 'lab/second', 'canonical_slug': 'lab/second-v1'},
            {'id': WONDER, 'canonical_slug': 'meta/muse-wonder-v1',
             'reasoning': {'supported_efforts': ['medium']}},
        ]}
        calls = []
        fail_judge = {('two', 'lab/first')}

        def api(url, key, timeout, payload=None):
            if url.endswith('/models'):
                return catalog
            model = payload['model']
            if model == WONDER:
                data = json.loads(payload['messages'][1]['content'])
                answer = data['output']
                calls.append(('judge', answer))
                prompt, candidate = answer.split('|')
                if (prompt, candidate) in fail_judge:
                    fail_judge.remove((prompt, candidate))
                    raise RuntimeError('temporary judge issue')
                scores = {'one': (True, 0.6), 'two': (True, 0.59), 'three': (False, 0.9)}
                passed, score = scores[prompt]
                content = json.dumps({'pass': passed, 'score': score, 'reason': 'Reason'})
            else:
                prompt = payload['messages'][1]['content']
                calls.append(('generate', model, prompt, payload.get('reasoning')))
                content = f'{prompt}|{model}'
            return {'model': model, 'choices': [{'message': {'content': content}}]}

        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                patch.dict(os.environ, OPENROUTER_API_KEY='key'), patch.object(app, 'api_json', side_effect=api):
            root = Path(folder)
            (root / 'models.txt').write_text('~lab/latest\nlab/second\n~lab/latest\n')
            (root / 'judges.txt').write_text(f'{WONDER}\n')
            (root / 'system-prompt.md').write_text('system')
            user_messages = root / 'user-messages.md'
            user_messages.write_text('# First\none\n# Second\ntwo\n')
            results_path = root / 'evaluation-results' / 'results-meta-muse-wonder-medium.json'

            self.assertEqual(app.main(['--dry-run'], root), 0)
            self.assertEqual(calls, [])
            self.assertFalse(results_path.exists())

            self.assertEqual(app.main([], root), 1)
            self.assertEqual([call[0] for call in calls], ['generate'] * 4 + ['judge'] * 4)
            self.assertIn(('generate', 'lab/first', 'one', {'effort': 'low'}), calls)
            self.assertIn(('generate', 'lab/second', 'one', None), calls)
            results = json.loads(results_path.read_text())['results']
            self.assertEqual([row['status'] for row in results], ['pass', 'error', 'pass', 'fail'])
            self.assertEqual([row['reasoning_level'] for row in results],
                             ['low', 'low', 'fixed (no reasoning control)', 'fixed (no reasoning control)'])

            calls.clear()
            self.assertEqual(app.main([], root), 0)
            self.assertEqual(calls, [('judge', 'two|lab/first')])
            calls.clear()
            user_messages.write_text('# Renamed\none\n# Second\ntwo\n')
            self.assertEqual(app.main([], root), 0)
            self.assertEqual(calls, [])
            report = json.loads(results_path.read_text())
            self.assertEqual(report['results'][0]['topic'], 'Renamed')
            self.assertTrue(all(row['response_cached'] and row['verdict_cached'] for row in report['results']))

            self.assertEqual(app.main(['--reasoning', 'default'], root), 0)
            self.assertCountEqual(calls, [('generate', 'lab/first', 'one', None),
                                          ('generate', 'lab/first', 'two', None),
                                          ('judge', 'one|lab/first'), ('judge', 'two|lab/first')])
            calls.clear()
            user_messages.write_text('# Renamed\none\n# Second\nthree\n')
            self.assertEqual(app.main([], root), 0)
            self.assertEqual([call[0] for call in calls], ['generate'] * 2 + ['judge'] * 2)
            self.assertEqual(json.loads(results_path.read_text())['results'][1]['status'], 'fail')

            calls.clear()
            catalog['data'][-1]['canonical_slug'] = 'meta/muse-wonder-v2'
            self.assertEqual(app.main([], root), 0)
            self.assertEqual([call[0] for call in calls], ['judge'] * 4)

            calls.clear()
            catalog['data'][1]['canonical_slug'] = 'lab/first-v2'
            self.assertEqual(app.main([], root), 0)
            self.assertCountEqual(calls, [('generate', 'lab/first', 'one', {'effort': 'low'}),
                                          ('generate', 'lab/first', 'three', {'effort': 'low'}),
                                          ('judge', 'one|lab/first'), ('judge', 'three|lab/first')])


if __name__ == '__main__':
    unittest.main()
