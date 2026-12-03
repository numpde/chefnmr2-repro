"""Runtime startup and model tests preserve the SDK's process lifecycle."""

import json
import subprocess
from unittest.mock import patch

from operator_fixtures import RuntimeFixture
from make.runtime import Runtime


class RuntimeNormativeTests(RuntimeFixture):


    def test_model_passes_ordered_batches_and_replies_then_retires_project(self):
        runtime = Runtime('unix:///tmp/fake-docker.sock', 'localhost')
        batches = self.batches
        replies = [{'replies': ['first', 'second']}, {'replies': ['third']}]

        def run(command, **kwargs):
            stdout = ''.join((json.dumps(reply) + '\n') for reply in replies) if command[-1] == 'manual' else ''

            return subprocess.CompletedProcess(command, 0, stdout=stdout)

        with patch.object(runtime, 'run', side_effect=run) as execute:
            runtime.test_model()

        calls = execute.call_args_list
        manual = next(call for call in calls if call.args[0][-1] == 'manual')
        validator = next(call for call in calls if '--batch-results' in call.args[0])

        self.assertEqual([json.loads(line) for line in manual.kwargs['input'].splitlines()], batches)
        self.assertEqual(json.loads(validator.kwargs['input']), replies)
        self.assertLess(calls.index(manual), calls.index(validator))
        commands = [call.args[0] for call in calls]
        projects = {command[command.index('--project-name') + 1] for command in commands}

        self.assertEqual(commands[0][-2:], ['--case', '/tests/model/cases/single.json'])
        self.assertEqual(len(projects), 1)
        self.assertIn('down', commands[-1])
        self.assertIn('--remove-orphans', commands[-1])
        self.assertIn('--volumes', commands[-1])
