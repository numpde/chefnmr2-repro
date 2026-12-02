"""Prepare ANTLR once offline and retain a private wheel, metadata and inputs."""

import argparse
import hashlib
import json
import logging
from pathlib import Path
import shutil
import subprocess

from make.build import Build, ROOT, digest
from make.bootstrap.acquisition.tools.work import NoRetainedOutput, checkout_image_lease, latest_output, read_record, run_lock, write_record

log = logging.getLogger(__name__)


def captured(source, destination, checksum):
    with source.open('rb') as reader, destination.open('xb') as writer:
        shutil.copyfileobj(reader, writer, length=65536)

    if digest(destination) != checksum:
        raise ValueError(f'Cannot prepare ANTLR: {source=!s} does not match {checksum=!s}')


def acquire(build, tool, tool_sha256):
    image = build.image('python313')

    build.require_image(image)

    with build.operation('antlr-acquire', 'antlr') as run:
        stage = run / 'inputs'
        declaration = ROOT / 'builds/antlr/source.json'
        captured(declaration, stage / 'source.json', digest(declaration))
        build.run(
            build.acquisition_command(
                image,
                [
                    (build.pool, '/pool'),
                    (stage / 'source.json', '/source.json'),
                    (ROOT / 'make/bootstrap/acquisition/acquisition_tool/adapters/public_release.py', '/public_release.py'),
                ],
                [
                    '-B',  # Keep bytecode out of the captured source mounts.
                    '/public_release.py',  # Execute the verified shared artifact owner.
                    '--declaration',
                    '/source.json',  # Read the source archive URL, name and digest.
                    '--pool',
                    '/pool',  # Publish verified archive bytes in the shared pool.
                ],
                writable_pool=True,
            )
        )

        captured(tool, stage / 'wheelhouse.pyz', tool_sha256)
        captured(ROOT / 'builds/antlr/pylock.toml', stage / 'pylock.toml', digest(ROOT / 'builds/antlr/pylock.toml'))

        result = build.run(
            build.acquisition_command(
                image,
                [(build.pool, '/pool'), (stage, '/stage')],
                [
                    '-B',  # Keep bytecode out of the captured tool mount.
                    '/stage/wheelhouse.pyz',  # Run the independently verified tool.
                    'acquire',  # Acquire the complete locked backend closure.
                    '--lock',  # Follow the committed backend wheel selection.
                    '/stage/pylock.toml',  # Resolve no packages during acquisition.
                    '--pool',  # Publish verified backend wheels in the shared pool.
                    '/pool',  # Use the same pool as the source archive acquisition.
                ],
                writable_pool=True,
            ), stdout=subprocess.PIPE, text=True,
        )
        source = json.loads((stage / 'source.json').read_text())
        if digest(build.pool / source['name']) != source['sha256']:
            raise ValueError('Cannot publish ANTLR acquisition: the pooled source differs from its captured declaration')
        write_record(run / 'result.json', {'source': source, 'backend': json.loads(result.stdout)})


def verify_retained(destination, identity, build_inputs):
    """Reuse only a complete result whose recorded inputs and retained bytes agree."""
    receipt = json.loads((destination / 'build.json').read_text())

    if (receipt.get('build_identity') != identity) or (receipt.get('build_inputs') != build_inputs):
        raise ValueError(f'Cannot reuse prepared ANTLR: {destination=!s} records different build inputs')

    for record in (receipt['wheel'], receipt['metadata']):
        name = record['filename']

        if Path(name).name != name:
            raise ValueError(f'Cannot reuse prepared ANTLR: {name=} is not a retained artifact filename')

        if digest(destination / name) != record['sha256']:
            raise ValueError(f'Cannot reuse prepared ANTLR: retained {name=} has a different SHA-256')

    for (name, checksum) in receipt['inputs'].items():
        if Path(name).name != name:
            raise ValueError(f'Cannot reuse prepared ANTLR: {name=} is not a retained input filename')

        if digest(destination / 'inputs' / name) != checksum:
            raise ValueError(f'Cannot reuse prepared ANTLR: retained input {name=} has a different SHA-256')

    return receipt


def prepare(build, tool, tool_sha256):
    """The caller verifies the independent tool pin before invoking this lane."""
    directory = ROOT / 'builds/antlr'
    image = build.image('python313')

    build.require_image(image)

    with checkout_image_lease(ROOT, exclusive=True), build.operation('antlr-prepare', 'antlr') as run:
        stage = run / 'inputs/build'
        inputs = stage / 'inputs'

        inputs.mkdir(parents=True)
        for path in (
            directory / 'source.json',
            directory / 'pyproject.toml',
            directory / 'pylock.toml',
            ROOT / 'containers/antlr/prepare.py',
        ):
            captured(path, inputs / path.name, digest(path))

        source = json.loads((inputs / 'source.json').read_text())
        if Path(source['name']).name != source['name']:
            raise ValueError('Cannot prepare ANTLR: the captured source must name one archive filename')
        captured(build.pool / source['name'], inputs / source['name'], source['sha256'])
        captured(tool, inputs / 'wheelhouse.pyz', tool_sha256)

        build_inputs = {
            'source_sha256': source['sha256'],
            'source_declaration_sha256': digest(inputs / 'source.json'),
            'backend_lock_sha256': digest(inputs / 'pylock.toml'),
            'backend_project_sha256': digest(inputs / 'pyproject.toml'),
            'recipe_sha256': digest(inputs / 'prepare.py'),
            'wheelhouse_sha256': tool_sha256,
            'image': image,
        }

        identity = hashlib.sha256(json.dumps(build_inputs, sort_keys=True).encode()).hexdigest()
        try:
            selected, facts = latest_output(ROOT, 'antlr-prepare', build.host, 'antlr')
        except NoRetainedOutput:
            selected, facts = None, None
        if facts is not None and facts['build_identity'] == identity:
            with run_lock(ROOT):
                # Selection is a snapshot; a raced-away record must refuse reuse.
                read_record(selected)
                request_path = run / 'inputs/request.json'
                write_record(request_path, read_record(request_path) | {'dependencies': [selected.parent.name]})
            prepared_run = facts['prepared_run']
            if Path(prepared_run).name != prepared_run:
                raise ValueError('Cannot reuse prepared ANTLR: its output must name a retained run')
            destination = ROOT / 'tmp' / prepared_run / 'prepared'
            verify_retained(destination, identity, build_inputs)
            write_record(run / 'result.json', {'build_identity': identity, 'prepared_run': prepared_run, 'reused': True})
            log.info('Reusing verified prepared ANTLR: %s', destination)
            return destination

        scratch = stage / 'scratch'

        scratch.mkdir()

        mounts = [(build.pool, '/pool'), (inputs, '/inputs')]

        def check(*arguments):
            result = build.run(
                build.container(image, mounts, scratch=scratch) + [
                    '-B',  # Keep bytecode out of the captured source mounts.
                    '/inputs/wheelhouse.pyz',  # Run the independently verified tool.
                    'check',  # Verify the complete backend wheel closure offline.
                    '--lock',  # Select the captured build dependency lock.
                    '/inputs/pylock.toml',  # Resolve no packages during preparation.
                    '--pool',  # Read backend wheels from the shared pool.
                    '/pool',  # Keep the pool read-only throughout preparation.
                    *arguments,  # Add the requested disposable installation projection.
                ],
                stdout=subprocess.PIPE,
                text=True,
            )

            return json.loads(result.stdout)

        entries = check()['artifact_entries']

        destinations = {
            'artifacts': [
                {
                    'source_path': entry['source_path'],
                    'sha256': entry['sha256'],
                    'destination': '/inputs/backend/' + entry['filename'],
                }
                for entry in entries
            ],
        }

        (inputs / 'destinations.json').write_text(json.dumps(destinations))

        # /inputs is read-only; check publishes its projection through scratch.
        check(
            '--requirements',  # Let Wheelhouse render pip's hashed installation input.
            '/scratch/build-install.txt',  # Publish only in this run's writable scratch.
            '--destination-map',  # Map every selected wheel into the captured backend.
            '/inputs/destinations.json',  # Keep installation paths independent of the host.
        )

        shutil.copyfile(scratch / 'build-install.txt', inputs / 'build-install.txt')

        backend = inputs / 'backend'

        backend.mkdir()

        for entry in entries:
            origin = Path(entry['source_path'])

            if not origin.is_relative_to('/pool'):
                raise ValueError(f'Cannot prepare ANTLR: its build lock selects a private wheel outside the shared pool: {origin=!s}')

            captured(build.pool / origin.relative_to('/pool'), backend / entry['filename'], entry['sha256'])

        log.info('Building ANTLR offline with %s', image)

        build.run(
            build.container(image, [(inputs, '/inputs')], scratch=scratch) + [
                '-B',  # Keep bytecode out of the captured recipe mount.
                '/inputs/prepare.py',  # Build the pinned source without networking.
            ]
        )

        output = scratch / 'prepared'
        receipt = json.loads((output / 'build.json').read_text())

        receipt.update(
            image=image,
            source=source,
            wheelhouse_sha256=tool_sha256,
            build_identity=identity,
            build_inputs=build_inputs,
        )

        retained_names = (
            'source.json',
            'pyproject.toml',
            'pylock.toml',
            'prepare.py',
            source['name'],
            'build-install.txt',
        )

        receipt['inputs'] = {name: digest(inputs / name) for name in retained_names}

        (output / 'build.json').write_text(json.dumps(receipt, indent=2) + '\n')

        # The native build has returned; move its captures with the output.
        inputs.rename(output / 'inputs')
        output.rename(run / 'prepared')
        prepared_run = run.name.removesuffix('.in-progress')
        write_record(run / 'result.json', {'build_identity': identity, 'prepared_run': prepared_run, 'reused': False})
        destination = ROOT / 'tmp' / prepared_run / 'prepared'
        log.info('Prepared ANTLR wheel, metadata and receipt: %s', destination)

    return destination



def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument('action', choices=('acquire', 'prepare'))
    parser.add_argument('--host', required=True, help='Resolved local Unix socket for the selected Docker context')
    parser.add_argument('--pool', required=True)
    parser.add_argument('--proxy')
    args = parser.parse_args()

    log.info('Starting antlr/%s', args.action)
    build = Build(args.host, args.pool, args.proxy)

    if args.action == 'acquire':
        (tool, checksum) = build.wheelhouse_artifacts(acquire=True)

        acquire(build, tool, checksum)
    else:
        (tool, checksum) = build.wheelhouse_artifacts()

        prepare(build, tool, checksum)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode)
