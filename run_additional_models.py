#!/usr/bin/env python3
"""Resume generation and judging for selected additions to the conversation eval."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.parse import quote

import conversational_partner_eval as evaluation
from query_models import run_models, save_json

ROOT = Path(__file__).resolve().parent
MODELS = ['google/gemini-3.8-flash', 'meta/muse-spark-1.3-contributor']
REPORT_DIR = ROOT / 'evaluation-results' / 'additional-models'


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def answer_path(model, entry):
    return ROOT / 'responses' / entry['topic'] / (quote(model, safe='') + '.md')


def generate(entry, system_prompt, api_key, timeout):
    directory = ROOT / 'responses' / entry['topic']
    directory.mkdir(parents=True, exist_ok=True)
    missing = [model for model in MODELS if not answer_path(model, entry).is_file()]
    if not missing:
        return 0
    print('Generating: ' + entry['topic'], flush=True)
    return run_models(missing, system_prompt, entry['prompt'], api_key, directory, timeout)


def judge(model, entry, api_key, timeout):
    destination = REPORT_DIR / 'verdicts' / quote(model, safe='') / (entry['topic'] + '.json')
    path = answer_path(model, entry)
    output = path.read_text(encoding='utf-8').strip() if path.exists() else ''
    fingerprint = digest(json.dumps([entry['prompt'], output, evaluation.RUBRIC, evaluation.JUDGE_MODEL]))
    if destination.exists():
        cached = json.loads(destination.read_text())
        if cached.get('fingerprint') == fingerprint and cached['status'] in ('pass', 'fail'):
            return cached
    result = evaluation.grade_case(model, entry, ROOT / 'responses', api_key, timeout)
    result['fingerprint'] = fingerprint
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_json(destination, result)
    print(f"Judged: {model} / {entry['topic']}: {result['status']} "
          f"score={result.get('score', 'n/a')}", flush=True)
    return result


def build_report(results):
    report = {'judge': evaluation.JUDGE_MODEL, 'min_score': evaluation.MIN_SCORE,
              'results': results, 'summary': {}}
    for model in MODELS:
        judged = [r for r in results if r['model'] == model]
        generated = []
        for entry in evaluation.CASES:
            path = answer_path(model, entry).with_suffix('.json')
            if path.exists():
                generated.append(json.loads(path.read_text()))
        scores = [r['score'] for r in judged if 'score' in r]
        costs = [r.get('usage', {}).get('cost') for r in generated]
        judge_costs = [r.get('usage', {}).get('cost') for r in judged if 'score' in r]
        report['summary'][model] = {
            'responses': len(generated),
            'resolved_models': sorted({r['model'] for r in generated if 'model' in r}),
            'passed': sum(r['status'] == 'pass' for r in judged),
            'failed': sum(r['status'] == 'fail' for r in judged),
            'errors': sum(r['status'] == 'error' for r in judged),
            'skipped': sum(r['status'] == 'skip' for r in judged),
            'mean_score': sum(scores) / len(scores) if scores else None,
            'response_cost_usd': sum(c for c in costs if c is not None),
            'response_costs_missing': sum(c is None for c in costs),
            'judge_cost_usd': sum(c for c in judge_costs if c is not None),
            'judge_costs_missing': sum(c is None for c in judge_costs),
            'prompt_tokens': sum(r.get('usage', {}).get('prompt_tokens', 0) for r in generated),
            'completion_tokens': sum(r.get('usage', {}).get('completion_tokens', 0) for r in generated),
        }
    save_json(REPORT_DIR / 'results.json', report)
    lines = ['# Additional conversation models', '',
             f'Ten original prompts and the existing system prompt. Only the {len(MODELS)} selected models were run.',
             f'Judge: `{evaluation.JUDGE_MODEL}`; pass requires a true verdict and score ≥ {evaluation.MIN_SCORE}.',
             'Uses the converted Python judge with the original rubric; scores are not guaranteed to match Ori’s wrapper.', '',
             '| Model | Pass | Mean score | Responses (USD) | Judging (USD) |',
             '| --- | ---: | ---: | ---: | ---: |']
    for model, summary in report['summary'].items():
        score = f"{summary['mean_score']:.3f}" if summary['mean_score'] is not None else 'n/a'
        lines.append(f"| {model} | {summary['passed']}/10 | {score} | "
                     f"${summary['response_cost_usd']:.6f} | ${summary['judge_cost_usd']:.6f} |")
    lines += ['', 'Costs are the API-reported `usage.cost` in USD, including any billed tools.', '',
              '| Model | Topic | Result | Score | Reason |', '| --- | --- | --- | ---: | --- |']
    for result in results:
        reason = result['reason'].replace('|', '\\|').replace('\n', ' ')
        lines.append(f"| {result['model']} | {result['topic']} | {result['status']} | "
                     f"{result.get('score', 'n/a')} | {reason} |")
    (REPORT_DIR / 'results.md').write_text('\n'.join(lines) + '\n')
    return report


def main():
    global MODELS, REPORT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['generate', 'judge', 'all'], default='all')
    parser.add_argument('--timeout', type=float, default=600)
    parser.add_argument('--topic-workers', type=int, default=3,
                        help='Concurrent prompt groups during generation (default: 3)')
    parser.add_argument('--model', action='append', help='Model ID to add; repeat for multiple models')
    parser.add_argument('--report-dir', type=Path, default=REPORT_DIR,
                        help='Separate report directory for this batch')
    args = parser.parse_args()
    if args.topic_workers < 1:
        parser.error('--topic-workers must be at least 1')
    if args.model:
        MODELS = list(dict.fromkeys(args.model))
    REPORT_DIR = args.report_dir.resolve()
    api_key = os.environ.get('OPENROUTER_API_KEY', '').strip()
    if not api_key:
        parser.error('Set OPENROUTER_API_KEY')
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    system_prompt = (ROOT / 'system-prompt.md').read_text(encoding='utf-8')
    manifest = REPORT_DIR / 'inputs.json'
    inputs = {'models': MODELS, 'cases': evaluation.CASES, 'system_prompt': system_prompt,
              'rubric': evaluation.RUBRIC, 'judge': evaluation.JUDGE_MODEL}
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous['inputs'] != inputs:
            parser.error('Inputs changed since the run began; preserve the prior report before rerunning')
    else:
        old_files = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (ROOT / 'responses').glob('*/*') if p.is_file()}
        save_json(manifest, {'started_at': datetime.now(timezone.utc).isoformat(),
                             'inputs': inputs, 'existing_files_sha256': old_files})
    if args.phase in ('generate', 'all'):
        with ThreadPoolExecutor(max_workers=args.topic_workers) as pool:
            pending = [pool.submit(generate, entry, system_prompt, api_key, args.timeout)
                       for entry in evaluation.CASES]
            failures = sum(future.result() for future in as_completed(pending))
        print(f'Generation complete: {failures} errors', flush=True)
    if args.phase in ('judge', 'all'):
        with ThreadPoolExecutor(max_workers=6) as pool:
            pending = [pool.submit(judge, model, entry, api_key, args.timeout)
                       for model in MODELS for entry in evaluation.CASES]
            results = [future.result() for future in as_completed(pending)]
        results.sort(key=lambda r: (MODELS.index(r['model']),
                                   next(i for i, c in enumerate(evaluation.CASES) if c['topic'] == r['topic'])))
        report = build_report(results)
        print(json.dumps(report['summary'], indent=2), flush=True)
        return int(any(r['status'] in ('error', 'skip') for r in results))
    return int(bool(failures))


if __name__ == '__main__':
    sys.exit(main())
