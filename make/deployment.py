"""Describe Chef deployment and qualification inputs and results."""

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import re
import shlex
from typing import Any

from hub.deployment import observed_service_images, service_probe, write_argv
from hub.work import read_record, write_record


def compose_argv(root, deployment, *, api=False, project=None, extra_files=()):
    """Select the actual Chef deployment and scientific qualification overlays."""
    root = Path(root).resolve(strict=True)
    directory = root / 'deployments' / deployment

    if not deployment:
        raise ValueError('Select DEPLOYMENT explicitly for Compose operations')

    if (re.fullmatch(r'[a-z0-9][a-z0-9_-]*', deployment) is None) or not directory.is_dir():
        raise ValueError(f'Cannot select DEPLOYMENT={deployment!r}: choose an existing deployments directory')

    command = [
        'compose',
        '--project-directory',
        str(root),
        '--env-file',
        '/dev/null',
        '-f',
        str(root / 'compose/inference.yaml'),
        '-f',
        str(directory / 'compose.yaml'),
    ]

    if not api:
        command += ['--profile', 'manual']

    if api:
        command += ['-f', str(root / 'compose/provider.yaml'), '-f', str(directory / 'provider.yaml')]

    for path in extra_files:
        command += ['-f', str(root / path)]

    if project:
        command += ['--project-name', project]

    return command


def selected_images(rendered: dict[str, Any], roles: Sequence[str] = ()) -> list[str]:
    services = rendered['services']

    if roles:
        return [services[role]['image'] for role in roles]

    return [service['image'] for service in services.values() if not service.get('profiles')]


def model_result(operation_run: Path) -> None:
    """Record Chef's qualified phases and their admitted image identities."""
    services = read_record(operation_run / 'inputs/image-selection/deployment.json')['services']

    write_record(
        operation_run / 'tests.json',
        {
            'phases': ['cold-warm', 'sdk-ordered-batches', 'reply-validation'],
            'images': [
                {'profile': services[role]['profile'], 'id': services[role]['image']}
                for role in ('manual', 'worker')
            ],
        },
    )


def provider_probe(rendered_path, references_path, image_facts_path, prefix):
    """Select current provider image and command; SDK owns grant translation."""
    rendered = json.loads(Path(rendered_path).read_text())

    observed_images = observed_service_images(
        rendered,
        references_path=Path(references_path),
        image_facts_path=Path(image_facts_path)
    )

    service = rendered['services']['provider']
    command = service['command']

    if not isinstance(command, list) or not all(isinstance(value, str) for value in command):
        raise ValueError('Cannot prepare provider preflight: command must be a literal argument list')

    # Runtime volumes are deliberately omitted. Pass every bind so the shared
    # projector refuses writable binds instead of silently dropping them.
    mounts = []

    for volume in service.get('volumes', []):
        if volume['type'] == 'bind':
            mounts.append(volume)
        elif volume['type'] != 'volume':
            raise ValueError(f'Cannot prepare provider preflight: unsupported provider mount {volume["type"]!r}')

    service_probe(rendered, 'provider', observed_images['provider'], prefix, [*command, '--check-config'], mounts)


def model_probes(*, rendered_path: Path, operation_run: Path, image_profile: str) -> None:
    """Describe cold/warm, SDK runner, ordered batches and result validation."""
    rendered = read_record(rendered_path)
    captured_inputs = operation_run / 'inputs'

    observed_images = observed_service_images(
        rendered,
        references_path=captured_inputs / 'model-images.argv',
        image_facts_path=captured_inputs / 'model-images.jsonl',
    )

    worker_image = observed_images['worker']
    provider_image = observed_images['manual']
    service_profiles = read_record(captured_inputs / 'image-selection/services.json')

    if image_profile != service_profiles['worker']:
        raise ValueError(f'Cannot qualify Chef model: selected {image_profile=} differs from deployment worker profile {service_profiles["worker"]!r}')

    worker_service = rendered['services']['worker']
    manual_service = rendered['services']['manual']
    scientific_mounts = [mount for mount in worker_service.get('volumes', []) if mount.get('read_only')]

    readonly_manual_mounts = [
        mount
        for mount in manual_service.get('volumes', [])
        if mount.get('read_only') and (mount['type'] == 'bind')
    ]

    checker = [
        '-B',
        '/tests/model/check.py',
        '--config',
        '/config/provider.toml',
        '--manifest',
        '/checks/checkpoints.sha256',
    ]

    service_probe(
        rendered,
        'worker',
        worker_image,
        captured_inputs / 'cold',
        [*checker, '--case', '/tests/model/cases/single.json'],
        scientific_mounts,
        entrypoint='python',
        include_devices=True,
    )

    service_probe(
        rendered,
        'worker',
        worker_image,
        captured_inputs / 'runner',
        None,
        scientific_mounts,
        include_devices=True,
    )

    batch_input = ['python', '-B', '/tests/model/batches.py', 'emit', '/tests/model/cases/batch.json']
    manual_command = shlex.join(['python', '-B', 'manual.py', *manual_service['command']])
    batch_command = shlex.join(batch_input) + ' | ' + manual_command

    # Manual is an actual Chef scientific client; it borrows only the isolated
    # test runner's anonymous socket volume, added by the shell recipe.
    manual_mounts = readonly_manual_mounts

    service_probe(
        rendered,
        'manual',
        provider_image,
        captured_inputs / 'manual',
        ['-o', 'pipefail', '-c', batch_command],
        manual_mounts,
        entrypoint='bash',
    )

    batch_replies = ['python', '-B', '/tests/model/batches.py', 'collect']

    validation_command = (
        shlex.join(batch_replies)
        + ' | '
        + shlex.join(['python', *checker, '--case', '/tests/model/cases/batch.json', '--batch-results'])
    )

    service_probe(
        rendered,
        'worker',
        worker_image,
        captured_inputs / 'verify',
        ['-o', 'pipefail', '-c', validation_command],
        scientific_mounts,
        entrypoint='bash',
        include_devices=True,
    )


def manual_probe(*, rendered_path: Path, operation_run: Path) -> None:
    """Describe the real manual client and its isolated scientific runner."""

    rendered = read_record(rendered_path)
    manual_service = rendered['services']['manual']
    worker_service = rendered['services']['worker']
    manual_mounts = [mount for mount in manual_service.get('volumes', []) if mount['type'] == 'bind']
    worker_mounts = [mount for mount in worker_service.get('volumes', []) if mount.get('read_only')]
    worker_image = read_record(operation_run / 'inputs/worker-image.json')
    provider_image = read_record(operation_run / 'inputs/manual-image.json')

    service_probe(
        rendered,
        'worker',
        worker_image,
        operation_run / 'inputs/runner',
        None,
        worker_mounts,
        include_devices=True,
    )

    service_probe(rendered, 'manual', provider_image, operation_run / 'inputs/manual', None, manual_mounts)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='action', required=True)
    compose = commands.add_parser('compose-argv')

    compose.add_argument('root')
    compose.add_argument('deployment')
    compose.add_argument('output')
    compose.add_argument('--api', action='store_true')
    compose.add_argument('--project')
    compose.add_argument('--extra-file', action='append', default=[])
    images = commands.add_parser('images')

    images.add_argument('rendered', type=Path)
    images.add_argument('output', type=Path)
    images.add_argument('--role', action='append', default=[])
    probe = commands.add_parser('config-probe')

    probe.add_argument('rendered', type=Path)
    probe.add_argument('references', type=Path)
    probe.add_argument('image_facts', type=Path)
    probe.add_argument('prefix', type=Path)
    model = commands.add_parser('model-probes')

    model.add_argument('rendered', type=Path)
    model.add_argument('operation_run', type=Path)
    model.add_argument('image_profile')
    result = commands.add_parser('model-result')

    result.add_argument('operation_run', type=Path)
    manual = commands.add_parser('manual-probe')

    manual.add_argument('rendered', type=Path)
    manual.add_argument('operation_run', type=Path)
    args = parser.parse_args()

    if args.action == 'model-result':
        model_result(args.operation_run)
    elif args.action == 'manual-probe':
        manual_probe(rendered_path=args.rendered, operation_run=args.operation_run)
    elif args.action == 'model-probes':
        model_probes(
            rendered_path=args.rendered,
            operation_run=args.operation_run,
            image_profile=args.image_profile,
        )
    elif args.action == 'compose-argv':
        write_argv(
            args.output,
            compose_argv(args.root, args.deployment, api=args.api, project=args.project, extra_files=args.extra_file),
        )
    elif args.action == 'images':
        write_argv(args.output, selected_images(json.loads(args.rendered.read_text()), args.role))
    else:
        provider_probe(args.rendered, args.references, args.image_facts, args.prefix)


if __name__ == '__main__':
    main()
