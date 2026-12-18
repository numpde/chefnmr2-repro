"""Prove the product config check binds its real command and read-only files."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from make import deployment


class ConfigurationAdmissionTests(TestCase):
    def test_manual_and_model_plans_use_the_selected_role_facts(self):
        with TemporaryDirectory() as temporary:
            operation_run = Path(temporary)
            inputs = operation_run / 'inputs'

            (inputs / 'image-selection').mkdir(parents=True)
            rendered_path = inputs / 'rendered.json'

            config = {'type': 'bind', 'target': '/config', 'read_only': True}
            services = {
                'manual': {
                    'image': 'manual:local',
                    'command': ['--config', '/config/provider.toml'],
                    'volumes': [config, {'type': 'volume', 'target': '/run/runner'}],
                },
                'worker': {'image': 'worker:local'},
            }

            images = {
                'worker:local': {'id': 'sha256:' + 'b' * 64, 'user': '65532:65532'},
                'manual:local': {'id': 'sha256:' + 'a' * 64, 'user': '65532:65532'},
            }

            rendered_path.write_text(json.dumps({'services': services}))
            (inputs / 'image-facts.json').write_text(json.dumps(images))
            (inputs / 'image-selection/services.json').write_text(json.dumps({'worker': 'worker-cpu'}))

            for profile in (None, 'worker-cpu'):
                with self.subTest(profile=profile), patch.object(deployment, 'service_probe', autospec=True) as probe:
                    deployment.model_probes(rendered_path=rendered_path, operation_run=operation_run, image_profile=profile)

                    for call in probe.call_args_list:
                        role = call.args[1]

                        self.assertEqual(images[services[role]['image']], call.args[2])

                        if role == 'manual':
                            self.assertEqual([config], call.args[5])

                    self.assertEqual({'manual', 'worker'}, {call.args[1] for call in probe.call_args_list})

    def test_image_selection_retains_explicit_role_order_and_default_membership(self):
        rendered = {
            'services': {
                'manual': {'image': 'manual:local', 'profiles': ['manual']},
                'worker': {'image': 'worker:local'},
                'unselected': {'image': 'unselected:local', 'profiles': ['other']},
            }
        }

        with TemporaryDirectory(prefix='Chef command ') as temporary:
            directory = Path(temporary)
            source = directory / 'rendered.json'

            source.write_text(json.dumps(rendered))

            for (roles, expected) in (
                ([], ['worker:local']),
                (['manual', 'worker'], ['manual:local', 'worker:local']),
                (['worker', 'manual'], ['worker:local', 'manual:local']),
            ):
                with self.subTest(roles=roles):
                    output = directory / ('-'.join(roles or ['default']) + '.argv')
                    options = [option for role in roles for option in ('--role', role)]

                    with patch.object(sys, 'argv', ['deployment', 'images', str(source), str(output), *options]):
                        deployment.main()

                    self.assertEqual(b''.join((image.encode() + b'\0') for image in expected), output.read_bytes())

    def test_public_batch_stream_preserves_order_and_reports_malformed_replies(self):
        helper = Path(__file__).resolve().parents[2] / 'model/batches.py'

        with TemporaryDirectory() as temporary:
            case = Path(temporary) / 'batch.json'
            batches = [{'requests': [{'formula': 'C2H6O'}]}, {'requests': []}]

            case.write_text(json.dumps({'batches': batches}))

            emitted = subprocess.run(
                [sys.executable, '-I', '-B', str(helper), 'emit', str(case)],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )

            collected = subprocess.run(
                [sys.executable, '-I', '-B', str(helper), 'collect'],
                input=emitted.stdout,
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )

            self.assertEqual(batches, json.loads(collected.stdout))

            rejected = subprocess.run(
                [sys.executable, '-I', '-B', str(helper), 'collect'],
                input='broken JSON\n',
                capture_output=True,
                text=True,
                timeout=10,
            )

            self.assertNotEqual(0, rejected.returncode)
            self.assertIn('JSONDecodeError', rejected.stderr)

    def test_product_check_uses_current_image_and_sdk_grant_projection(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)

            rendered = {
                'services': {
                    'provider': {
                        'image': 'provider:local',
                        'command': ['--config', '/config/provider.toml'],
                        'volumes': [
                            {'type': 'bind', 'source': '/configuration', 'target': '/config', 'read_only': True},
                            {'type': 'volume', 'source': 'lifetime', 'target': '/run/provider-lifetime'},
                        ],
                    }
                }
            }

            rendered_path = directory / 'rendered.json'

            rendered_path.write_text(json.dumps(rendered))
            image_facts_path = directory / 'image-facts.json'
            image = {'id': 'sha256:' + 'a' * 64, 'user': '65532:65532'}

            image_facts_path.write_text(json.dumps({'provider:local': image}))

            with patch.object(deployment, 'service_probe', autospec=True) as shared_projection:
                deployment.provider_probe(rendered_path, image_facts_path, directory / 'config')

            arguments = shared_projection.call_args.args

            self.assertEqual('provider', arguments[1])
            self.assertEqual(image, arguments[2])
            self.assertEqual(['--config', '/config/provider.toml', '--check-config'], arguments[4])
            self.assertEqual([rendered['services']['provider']['volumes'][0]], arguments[5])
