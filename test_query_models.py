import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import query_models as app


class QueryModelsTests(unittest.TestCase):
    def test_request_contains_prompts_and_hosted_tools(self):
        response = {'choices': [{'message': {'content': 'Answer'}}]}
        with patch.object(app, 'urlopen', return_value=io.BytesIO(json.dumps(response).encode())) as call:
            self.assertEqual(app.query_model('vendor/model', 'system', 'user', 'secret', 30), response)
        request = call.call_args.args[0]
        body = json.loads(request.data)
        self.assertEqual(body['model'], 'vendor/model')
        self.assertEqual(body['messages'], [{'role': 'system', 'content': 'system'}, {'role': 'user', 'content': 'user'}])
        self.assertEqual(body['tools'], [{'type': 'openrouter:web_search'}, {'type': 'openrouter:datetime'}, {'type': 'openrouter:web_fetch'}])

    def test_parallel_execution_and_failure_isolation(self):
        barrier = threading.Barrier(3)

        def fake_query(model, *args):
            barrier.wait(timeout=5)  # Fails if requests are executed sequentially.
            if model == 'bad/model':
                raise RuntimeError('provider failed')
            return {'choices': [{'message': {'content': model}}]}

        with tempfile.TemporaryDirectory() as folder, patch.object(app, 'query_model', side_effect=fake_query):
            output = Path(folder)
            failures = app.run_models(['a/b', 'a%2Fb', 'bad/model'], 'system', 'user', 'secret', output)
            self.assertEqual(failures, 1)
            self.assertEqual((output / 'a%2Fb.md').read_text(), 'a/b\n')
            self.assertEqual((output / 'a%252Fb.md').read_text(), 'a%2Fb\n')
            self.assertTrue((output / 'bad%2Fmodel.error.json').exists())
            self.assertTrue((output / 'a%2Fb.json').exists())

    def test_invalid_response_is_not_success(self):
        for response in ({'error': {'message': 'Failed'}}, {'choices': []},
                         {'choices': [{'message': {'content': None}}]}):
            with self.assertRaises(ValueError):
                app.answer_text(response)


if __name__ == '__main__':
    unittest.main()
