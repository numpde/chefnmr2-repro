"""Pure Compose selection and provider admission for the shared deployment owner."""

import argparse
import json
from pathlib import Path
import re

from make.bootstrap.acquisition.tools.deployment import service_probe, write_argv


def compose_argv(root, deployment, *, api=False, project=None, extra_files=()):
    """One Compose file-selection authority for deployment and Runtime callers."""
    root = Path(root).resolve(strict=True)
    directory = root / 'deployments' / deployment
    if not deployment:
        raise ValueError('Select DEPLOYMENT explicitly for Compose operations')
    if re.fullmatch(r'[a-z0-9][a-z0-9_-]*', deployment) is None or not directory.is_dir():
        raise ValueError(f'Cannot select DEPLOYMENT={deployment!r}: choose an existing deployments directory')

    command = ['compose', '--project-directory', str(root), '--env-file', '/dev/null',
               '-f', str(root / 'compose/inference.yaml'), '-f', str(directory / 'compose.yaml')]
    if not api:
        command += ['--profile', 'manual']
    if api:
        command += ['-f', str(root / 'compose/provider.yaml'), '-f', str(directory / 'provider.yaml')]
    for path in extra_files:
        command += ['-f', str(root / path)]
    if project:
        command += ['--project-name', project]
    return command


def selected_images(rendered):
    return [service['image'] for service in rendered['services'].values() if not service.get('profiles')]


def provider_probe(rendered_path, references_path, image_facts_path, prefix):
    """Select current provider image and command; SDK owns grant translation."""
    rendered = json.loads(Path(rendered_path).read_text())
    raw_references = Path(references_path).read_bytes()
    if raw_references and not raw_references.endswith(b'\0'):
        raise ValueError('Cannot prepare provider preflight: image reference list is not NUL terminated')
    references = [part.decode() for part in raw_references.split(b'\0')[:-1]]
    facts = [json.loads(line) for line in Path(image_facts_path).read_text().splitlines() if line]
    if len(references) != len(facts):
        raise ValueError('Cannot prepare provider preflight: image references and inspections differ in count')
    if references != selected_images(rendered):
        raise ValueError('Cannot prepare provider preflight: inspected refs do not match rendered Compose order')

    service = rendered['services']['provider']
    reference = service['image']
    index = references.index(reference)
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

    service_probe(rendered, 'provider', facts[index], prefix,
                  [*command, '--check-config'], mounts)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='action', required=True)
    compose = commands.add_parser('compose-argv')
    compose.add_argument('root'); compose.add_argument('deployment'); compose.add_argument('output')
    compose.add_argument('--api', action='store_true'); compose.add_argument('--project')
    compose.add_argument('--extra-file', action='append', default=[])
    images = commands.add_parser('images')
    images.add_argument('rendered', type=Path); images.add_argument('output', type=Path)
    probe = commands.add_parser('config-probe')
    probe.add_argument('rendered', type=Path); probe.add_argument('references', type=Path)
    probe.add_argument('image_facts', type=Path); probe.add_argument('prefix', type=Path)
    args = parser.parse_args()
    if args.action == 'compose-argv':
        write_argv(args.output, compose_argv(args.root, args.deployment, api=args.api,
                                             project=args.project, extra_files=args.extra_file))
    elif args.action == 'images':
        write_argv(args.output, selected_images(json.loads(args.rendered.read_text())))
    else:
        provider_probe(args.rendered, args.references, args.image_facts, args.prefix)


if __name__ == '__main__':
    main()
