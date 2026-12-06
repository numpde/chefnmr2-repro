"""ANTLR reuse preserves its scientific artifacts and their exact build inputs."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from hub.work import allocate_run, complete_run, read_record, write_record
from make.prepare_antlr import capture_source, preparation, verify_retained


class PreparationTests(TestCase):
    def setUp(self):
        self.repository_root = Path(self.enterContext(TemporaryDirectory()))
        self.pool = self.repository_root / 'pool'

        self.pool.mkdir()
        self.source_bytes = b'pinned ANTLR source'

        (self.pool / 'source.tar.gz').write_bytes(self.source_bytes)
        self.source = {'name': 'source.tar.gz', 'sha256': hashlib.sha256(self.source_bytes).hexdigest()}
        self.endpoint = 'unix:///selected-engine.sock'

    def test_capture_uses_the_retained_transfer_adapter(self) -> None:
        """Acquire with captured hub bytes without a provider-local source tree."""
        operation_run = self.repository_root / 'attempt'
        captured_inputs = operation_run / 'inputs'
        retained_adapter = captured_inputs / 'hub/acquisition_tool/adapters/public_release.py'

        retained_adapter.parent.mkdir(parents=True)
        retained_adapter.write_bytes(b'retained transfer owner')

        for relative_name in ('builds/antlr/source.json', 'containers/antlr/prepare.py'):
            domain_input = self.repository_root / relative_name

            domain_input.parent.mkdir(parents=True)
            domain_input.write_bytes(b'exact domain input')

        capture_source(repository_root=self.repository_root, operation_run=operation_run)

        self.assertEqual(b'retained transfer owner', (captured_inputs / 'public_release.py').read_bytes())
        self.assertFalse((self.repository_root / 'make/bootstrap').exists())

    def candidate(self):
        operation_run = allocate_run(
            self.repository_root,
            'antlr-prepare',
            {
                'profile': 'antlr',
                'engine': self.endpoint,
                'revision': 'a' * 40,
                'dependencies': [],
            },
            'result.json',
        )

        inputs = operation_run / 'inputs'

        (inputs / 'intent/builds/antlr').mkdir(parents=True)
        (inputs / 'intent/builds/antlr/pyproject.toml').write_text('backend intent')
        (inputs / 'wheelhouse.lock').write_text('exact backend lock')
        (inputs / 'wheelhouse.pyz').write_bytes(b'issued tool')
        (inputs / 'prepare.py').write_text('ANTLR backend recipe')
        write_record(inputs / 'source.json', self.source)

        write_record(
            inputs / 'package.json',
            {
                'project': 'builds/antlr/pyproject.toml',
                'base': 'declared interpreter reference',
                'base-id': 'sha256:' + 'a' * 64,
            },
        )

        preparation(
            repository_root=self.repository_root,
            operation_run=operation_run,
            wheel_pool=self.pool,
            endpoint=self.endpoint,
        )

        return operation_run

    def completed_preparation(self):
        operation_run = self.candidate()
        inputs = operation_run / 'inputs'
        prepared = operation_run / 'prepared'

        (prepared / 'inputs').mkdir(parents=True)
        (prepared / 'artifact.whl').write_bytes(b'ANTLR wheel')
        (prepared / 'artifact.whl.metadata').write_bytes(b'ANTLR metadata')
        (prepared / 'inputs/prepare.py').write_text('ANTLR backend recipe')
        identity = (inputs / 'build-identity.txt').read_text().strip()
        build_inputs = read_record(inputs / 'build-inputs.json')

        receipt = {
            'build_identity': identity,
            'build_inputs': build_inputs,
            'wheel': {'filename': 'artifact.whl', 'sha256': hashlib.sha256(b'ANTLR wheel').hexdigest()},
            'metadata': {'filename': 'artifact.whl.metadata', 'sha256': hashlib.sha256(b'ANTLR metadata').hexdigest()},
            'inputs': {'prepare.py': hashlib.sha256(b'ANTLR backend recipe').hexdigest()},
        }

        write_record(prepared / 'build.json', receipt)
        completed_name = operation_run.name.removesuffix('.in-progress')

        complete_run(
            self.repository_root,
            operation_run,
            {
                'build_identity': identity,
                'prepared_run': completed_name,
                'reused': False,
            },
            'success',
        )

        return self.repository_root / 'tmp' / completed_name

    def test_matching_preparation_reuses_and_protects_the_exact_selected_run(self):
        completed = self.completed_preparation()
        candidate = self.candidate()

        self.assertEqual('sha256:' + 'a' * 64, read_record(candidate / 'inputs/build-inputs.json')['image'])
        self.assertEqual('true\n', (candidate / 'inputs/reused.txt').read_text())
        self.assertEqual([completed.name], read_record(candidate / 'inputs/request.json')['dependencies'])
        self.assertEqual(completed.name, read_record(candidate / 'result.json')['prepared_run'])

    def test_corrupted_preparation_refuses_instead_of_replacing_it(self):
        completed = self.completed_preparation()

        (completed / 'prepared/artifact.whl').write_bytes(b'corrupted')

        with self.assertRaisesRegex(ValueError, 'different SHA-256'):
            self.candidate()

        self.assertEqual(b'corrupted', (completed / 'prepared/artifact.whl').read_bytes())

    def test_input_mismatch_refuses_the_retained_artifact(self):
        completed = self.completed_preparation()
        receipt = read_record(completed / 'prepared/build.json')

        with self.assertRaisesRegex(ValueError, 'build inputs differ'):
            verify_retained(
                completed / 'prepared',
                receipt['build_identity'],
                receipt['build_inputs'] | {'recipe_sha256': 'changed'},
            )
