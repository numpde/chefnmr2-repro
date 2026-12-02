"""Preparation retains one verified result and retires failed private work."""

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from operator_fixtures import OperatorFixture, ROOT
from make import prepare_antlr
from make.bootstrap.acquisition.tools.work import clean_runs, read_record
from datetime import UTC, datetime, timedelta


class Builder:
    """Substitute external tool/build results while exercising real host lifecycles."""

    def __init__(self, pool, failure=None):
        self.host = 'unix:///fixture.sock'
        self.pool = pool
        self.failure = failure
        self.build_calls = 0

    operation = prepare_antlr.Build.operation

    def bake(self, profile):
        return {'args': {'PYTHON_BASE': 'pinned-test-image'}}

    def image(self, service):
        if service != 'python313':
            raise AssertionError('ANTLR must use its committed backend interpreter')
        return 'pinned-test-image'
    def require_image(self, image):
        pass

    def container(self, image, mounts, scratch=None):
        self.scratch = scratch

        return ['container']

    def run(self, arguments, **options):
        if arguments[0] == 'git':
            return SimpleNamespace(stdout='fixture-revision\n')
        if 'check' in arguments:
            if '--requirements' in arguments:
                (self.scratch / 'build-install.txt').write_text('')

            return SimpleNamespace(stdout=json.dumps({'artifact_entries': []}))

        self.build_calls += 1
        output = self.scratch / 'prepared'

        output.mkdir()
        (output / 'result.whl').write_bytes(b'verified wheel fixture')

        if self.failure is not None:
            raise self.failure

        (output / 'result.whl.metadata').write_bytes(b'verified metadata fixture')

        receipt = {
            key: {
                'filename': name,
                'sha256': hashlib.sha256((output / name).read_bytes()).hexdigest(),
            }
            for (key, name) in (
                ('wheel', 'result.whl'),
                ('metadata', 'result.whl.metadata'),
            )
        }

        (output / 'build.json').write_text(json.dumps(receipt))


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()

        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.pool = self.root / 'pool'

        self.pool.mkdir()

        directory = self.root / 'builds/antlr'

        directory.mkdir(parents=True)
        (self.pool / 'source.tar.gz').write_bytes(b'pinned source fixture')

        source = {
            'name': 'source.tar.gz',
            'url': 'https://example.invalid/source.tar.gz',
            'sha256': hashlib.sha256(b'pinned source fixture').hexdigest(),
        }

        (directory / 'source.json').write_text(json.dumps(source))
        (directory / 'pyproject.toml').write_text('backend declaration fixture')
        (directory / 'pylock.toml').write_text('complete backend lock fixture')
        (self.root / 'containers/antlr').mkdir(parents=True)
        (self.root / 'containers/antlr/prepare.py').write_text('recipe fixture')

        self.tool = self.root / 'wheelhouse.pyz'

        self.tool.write_bytes(b'verified tool fixture')

        self.checksum = hashlib.sha256(self.tool.read_bytes()).hexdigest()
        self.root_patch = patch.object(prepare_antlr, 'ROOT', self.root)

        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        patcher = patch('make.build.ROOT', self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_acquisition_mounts_released_artifact_owner_with_captured_declaration(self):
        build = Builder(self.pool)

        with (
            patch.object(build, 'acquisition_command', create=True, return_value=['owned-acquisition']) as acquisition,
            patch.object(build, 'run', side_effect=lambda command, **options: SimpleNamespace(stdout='a' * 40 if command[0] == 'git' else '{}')),
        ):
            prepare_antlr.acquire(build, self.tool, self.checksum)

        run, = self.root.joinpath('tmp').glob('*_antlr-acquire')
        active = run.with_name(run.name + '.in-progress')
        acquisition.assert_any_call(
            'pinned-test-image',
            [(self.pool, '/pool'),
             (active / 'inputs/source.json', '/source.json'),
             (self.root / 'make/bootstrap/acquisition/acquisition_tool/adapters/public_release.py', '/public_release.py')],
            ['-B', '/public_release.py', '--declaration', '/source.json', '--pool', '/pool'],
            writable_pool=True,
        )
        self.assertEqual((self.root / 'builds/antlr/source.json').read_bytes(), (run / 'inputs/source.json').read_bytes())
        self.assertEqual(self.tool.read_bytes(), (run / 'inputs/wheelhouse.pyz').read_bytes())

    def test_repeat_reuses_one_verified_result(self):
        build = Builder(self.pool)
        first = prepare_antlr.prepare(build, self.tool, self.checksum)
        second = prepare_antlr.prepare(build, self.tool, self.checksum)

        self.assertEqual(second, first)
        self.assertEqual(build.build_calls, 1)
        self.assertEqual(len(list((self.root / 'tmp').glob('*_antlr-prepare'))), 2)
        self.assertFalse((self.root / 'tmp/prepared').exists())
        self.assertFalse((self.root / 'tmp/antlr').exists())
        newest = max((self.root / 'tmp').glob('*_antlr-prepare'))
        self.assertEqual(read_record(newest / 'inputs/request.json')['dependencies'], [first.parent.name])
        clean_runs(self.root, now=datetime.now(UTC) + timedelta(days=31))
        self.assertTrue((first / 'result.whl').is_file())

    def test_changed_tool_prepares_a_distinct_result(self):
        build = Builder(self.pool)
        first = prepare_antlr.prepare(build, self.tool, self.checksum)

        self.tool.write_bytes(b'updated verified tool fixture')

        checksum = hashlib.sha256(self.tool.read_bytes()).hexdigest()
        second = prepare_antlr.prepare(build, self.tool, checksum)

        self.assertNotEqual(second, first)
        self.assertEqual(build.build_calls, 2)
        self.assertEqual(json.loads((second / 'build.json').read_text())['wheelhouse_sha256'], checksum)
        self.assertFalse((self.root / 'tmp/antlr').exists())

    def test_corruption_refuses_replacement(self):
        build = Builder(self.pool)
        result = prepare_antlr.prepare(build, self.tool, self.checksum)

        (result / 'result.whl').write_bytes(b'changed retained wheel')

        with self.assertRaisesRegex(ValueError, 'different SHA-256'):
            prepare_antlr.prepare(build, self.tool, self.checksum)

        self.assertEqual(build.build_calls, 1)
        self.assertEqual((result / 'result.whl').read_bytes(), b'changed retained wheel')
        self.assertFalse((self.root / 'tmp/antlr').exists())

    def test_missing_success_record_refuses_new_external_work(self):
        build = Builder(self.pool)
        result = prepare_antlr.prepare(build, self.tool, self.checksum)
        (result.parent / 'result.json').unlink()
        with self.assertRaises(FileNotFoundError):
            prepare_antlr.prepare(build, self.tool, self.checksum)
        self.assertEqual(build.build_calls, 1)

    def test_failure_and_interruption_preserve_unconfirmed_mounted_inputs(self):
        for failure in (RuntimeError('builder failed'), KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__):
                build = Builder(self.pool, failure)

                with self.assertRaises(type(failure)):
                    prepare_antlr.prepare(build, self.tool, self.checksum)

                unfinished = list((self.root / 'tmp').glob('*_antlr-prepare.in-progress'))
                self.assertTrue(unfinished)
                self.assertTrue(all((run / 'inputs/build/inputs/source.json').is_file() for run in unfinished))
                self.assertFalse((self.root / 'tmp/prepared').exists())
                self.assertFalse((self.root / 'tmp/antlr').exists())


class PreparationCommandTests(unittest.TestCase):
    def test_acquisition_can_fetch_the_tool_and_preparation_only_verifies_it(self):
        for action in ('acquire', 'prepare'):
            with self.subTest(action=action):
                builder = Mock()
                builder.wheelhouse_artifacts.return_value = ('verified-tool', 'checksum')
                arguments = ['prepare_antlr.py', action, '--host', 'unix:///engine.sock', '--pool', '/pool']

                if action == 'acquire':
                    arguments += ['--proxy', 'none']

                with (
                    patch('sys.argv', arguments),
                    patch.object(prepare_antlr, 'Build', return_value=builder) as build,
                    patch.object(prepare_antlr, 'acquire') as acquire,
                    patch.object(prepare_antlr, 'prepare') as prepare,
                ):
                    prepare_antlr.main()

                build.assert_called_once_with('unix:///engine.sock', '/pool', 'none' if action == 'acquire' else None)

                if action == 'acquire':
                    builder.wheelhouse_artifacts.assert_called_once_with(acquire=True)
                    acquire.assert_called_once_with(builder, 'verified-tool', 'checksum')
                    prepare.assert_not_called()
                else:
                    builder.wheelhouse_artifacts.assert_called_once_with()
                    prepare.assert_called_once_with(builder, 'verified-tool', 'checksum')
                    acquire.assert_not_called()

    def test_tool_verification_failure_prevents_antlr_operations(self):
        for action in ('acquire', 'prepare'):
            with (
                self.subTest(action=action),
                patch('sys.argv', ['prepare_antlr.py', action, '--host', 'unix:///engine.sock', '--pool', '/pool']),
                patch.object(prepare_antlr, 'Build') as build,
                patch.object(prepare_antlr, 'acquire') as acquire,
                patch.object(prepare_antlr, 'prepare') as prepare,
            ):
                build.return_value.wheelhouse_artifacts.side_effect = ValueError('tool checksum mismatch')

                with self.assertRaisesRegex(ValueError, 'tool checksum mismatch'):
                    prepare_antlr.main()

                acquire.assert_not_called()
                prepare.assert_not_called()


class PreparationMakefileTests(OperatorFixture):
    def test_model_targets_remain_visible_in_default_help(self):
        result = self.run_make(cwd='/tmp')

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('make antlr/acquire', result.stdout)
        self.assertIn('make antlr/prepare', result.stdout)
        self.assertIn('make weights/sanitize', result.stdout)
        self.assertEqual(self.calls(), [])
        self.assertFalse(self.python_log.exists())

    def test_antlr_commands_use_the_model_helper_with_literal_inputs(self):
        pool = '/cache with spaces/$(touch UNEXPECTED)'

        for action in ('acquire', 'prepare'):
            with self.subTest(action=action):
                inputs = ['WHEELHOUSE=' + pool, 'DOCKER_CONTEXT=science']
                expected = ['-B', '-m', 'make.prepare_antlr', action, '--host', 'unix:///tmp/fake-docker.sock', '--pool', pool]

                if action == 'acquire':
                    inputs.append('PROXY_URL=none')
                    expected += ['--proxy', 'none']

                result = self.run_make('antlr/' + action, *inputs, cwd='/tmp')

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.python_arguments(), expected)
                self.assertFalse((self.directory / 'UNEXPECTED').exists())
