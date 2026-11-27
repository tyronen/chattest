#!/usr/bin/env python3
"""Query OpenRouter models concurrently using its hosted tools (Python 3.9+)."""
import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

ENDPOINT = 'https://openrouter.ai/api/v1/chat/completions'
TOOLS = [{'type': 'openrouter:' + name} for name in ('web_search', 'datetime', 'web_fetch')]


def query_model(model, system_prompt, user_message, api_key, timeout):
    payload = {
        'model': model,
        'messages': [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_message},
        ],
        'tools': TOOLS,
        'stream': False,
    }
    request = Request(ENDPOINT, data=json.dumps(payload).encode('utf-8'), headers={
        'Authorization': 'Bearer ' + api_key,
        'Content-Type': 'application/json',
    })
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'HTTP {exc.code}: {detail}') from exc
    except URLError as exc:
        raise RuntimeError(f'Connection failed: {exc.reason}') from exc


def answer_text(response):
    if response.get('error'):
        raise ValueError(json.dumps(response['error'], ensure_ascii=False))
    choices = response.get('choices')
    if not choices:
        raise ValueError('API response contains no choices')
    choice = choices[0]
    message = choice['message']
    if message.get('tool_calls'):
        raise ValueError('API returned unresolved tool calls instead of a final answer')
    content = message.get('content')
    if isinstance(content, list):
        content = '\n'.join(part['text'] for part in content
                            if part.get('type') == 'text' and isinstance(part.get('text'), str))
    if not content:
        content = message.get('refusal')
    if not isinstance(content, str) or not content.strip():
        raise ValueError('API response contains no answer text')
    if choice.get('finish_reason') == 'length':
        content += '\n\n[Response truncated by the model token limit.]'
    return content


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def run_models(models, system_prompt, user_message, api_key, output_dir, timeout=300):
    """Each worker handles one model; failures do not cancel other models."""
    def worker(model):
        stem = quote(model, safe='')
        try:
            response = query_model(model, system_prompt, user_message, api_key, timeout)
            save_json(output_dir / (stem + '.json'), response)
            text = answer_text(response)
            (output_dir / (stem + '.md')).write_text(text + '\n', encoding='utf-8')
            return True
        except Exception as exc:
            # Avoid accidentally persisting credentials echoed in an upstream error.
            error = str(exc).replace(api_key, '[REDACTED]')
            save_json(output_dir / (stem + '.error.json'), {'model': model, 'error': error})
            print(f'Failed: {model}: {error}', file=sys.stderr, flush=True)
            return False

    failures = 0
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        pending = {pool.submit(worker, model): model for model in models}
        for future in as_completed(pending):
            if future.result():
                print(f'Saved: {pending[future]}', flush=True)
            else:
                failures += 1
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--system_prompt_file', type=Path, default=Path('system-prompt.md'), help='System prompt text file')
    parser.add_argument('--models_file', type=Path, help='One OpenRouter model ID per line', default=Path('models.txt'))
    parser.add_argument('user_message_file', type=Path, help='User message text file')
    parser.add_argument('--output-dir', type=Path, default=Path('responses'))
    parser.add_argument('--timeout', type=float, default=300, help='Per-request socket timeout in seconds (default: 300)')
    args = parser.parse_args()
    api_key = os.environ.get('OPENROUTER_API_KEY', '').strip()
    if not api_key:
        parser.error('Set the OPENROUTER_API_KEY environment variable')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout must be a positive finite number')
    try:
        system_prompt = args.system_prompt_file.read_text(encoding='utf-8')
        user_message = args.user_message_file.read_text(encoding='utf-8')
        lines = args.models_file.read_text(encoding='utf-8').splitlines()
        models = list(dict.fromkeys(line.strip() for line in lines
                                    if line.strip() and not line.lstrip().startswith('#')))
        if not models:
            parser.error('The models file contains no model IDs')
        for model in models:
            if len(quote(model, safe='').encode('utf-8')) > 240:
                parser.error(f'Model ID is too long for an output filename: {model}')
        output_dir = args.output_dir / args.user_message_file.stem
        output_dir.mkdir(parents=True, exist_ok=False)
        print(f'Responses: {output_dir.resolve()}', flush=True)
        failures = run_models(models, system_prompt, user_message, api_key, output_dir, args.timeout)
    except (OSError, UnicodeError) as exc:
        parser.exit(1, f'Error: {exc}\n')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
