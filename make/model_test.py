"""Qualify ChefNMR2 checkpoints and ordered SDK batches in one isolated project."""

import json
import logging
import subprocess

log = logging.getLogger(__name__)


def check(runtime, *, root):
    batch_case = json.loads((root / 'tests/model/cases/batch.json').read_text())

    with runtime.isolated(extra_files=('compose/test-model.yaml',)) as command:
        checker = command + ['run', '--rm', '--no-deps', '-T', '--entrypoint', 'python', 'worker', '-B', '/tests/model/check.py', '--config', '/config/provider.toml', '--manifest', '/checks/checkpoints.sha256']

        log.info('Checking cold and warm upstream inference')
        runtime.run(checker + ['--case', '/tests/model/cases/single.json'])
        log.info('Cold and warm inference completed; starting SDK worker')
        runtime.run(command + ['up', '-d', '--no-build', '--pull', 'never', 'worker'])
        log.info('Checking ordered SDK batches and retirement')
        manual = runtime.run(command + ['run', '--rm', '--no-deps', '-T', 'manual'], input=''.join((json.dumps(batch) + '\n') for batch in batch_case['batches']), stdout=subprocess.PIPE, text=True)
        replies = [json.loads(line) for line in manual.stdout.splitlines()]

        log.info('Validating completed batch results')
        runtime.run(checker + ['--case', '/tests/model/cases/batch.json', '--batch-results'], input=json.dumps(replies), text=True)

    log.info('Model and SDK tests passed')
