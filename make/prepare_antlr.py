"""Describe ANTLR source preparation, retained reuse and scientific receipts.

The shell recipe runs the fixed acquisition/preparation phases. Shared package
and operation owners capture bytes, execute workers and publish their outcome.
"""

import argparse
import hashlib
import json
from pathlib import Path

from make.bootstrap.acquisition.tools.image_build import copy_input, digest, export_wheels, wheel_destinations
from make.bootstrap.acquisition.tools.work import NoRetainedOutput, latest_output, read_record, run_lock, write_record


def verify_retained(destination: Path, identity: str, build_inputs: dict) -> dict:
    """Refuse a mismatched or corrupted selected preparation before new work."""
    receipt = read_record(destination / 'build.json')

    if not ((receipt.get('build_identity') == identity) and (receipt.get('build_inputs') == build_inputs)):
        raise ValueError(f'Cannot reuse prepared ANTLR at {destination}: recorded build inputs differ')

    for artifact in (receipt['wheel'], receipt['metadata']):
        artifact_name = artifact['filename']

        if not (Path(artifact_name).name == artifact_name):
            raise ValueError('Cannot reuse prepared ANTLR: an artifact name is not one filename')

        if not (digest(destination / artifact_name) == artifact['sha256']):
            raise ValueError(f'Cannot reuse prepared ANTLR: retained {artifact_name} has a different SHA-256')

    for (input_name, expected_digest) in receipt['inputs'].items():
        if not (Path(input_name).name == input_name):
            raise ValueError('Cannot reuse prepared ANTLR: an input name is not one filename')

        if not (digest(destination / 'inputs' / input_name) == expected_digest):
            raise ValueError(f'Cannot reuse prepared ANTLR: retained input {input_name} has a different SHA-256')

    return receipt


def capture_source(*, repository_root: Path, operation_run: Path) -> None:
    """Bind the source declaration and backend recipe to this exact attempt."""
    captured_inputs = operation_run / 'inputs'

    for relative_name in ('builds/antlr/source.json', 'containers/antlr/prepare.py'):
        copy_input(input_path=repository_root / relative_name, captured_path=captured_inputs / Path(relative_name).name)

    copy_input(
        input_path=repository_root / 'make/bootstrap/acquisition/acquisition_tool/adapters/public_release.py',
        captured_path=captured_inputs / 'public_release.py',
    )


def preparation(*, repository_root: Path, operation_run: Path, wheel_pool: Path, endpoint: str) -> None:
    """Admit exact source bytes and select one matching completed preparation."""
    captured_inputs = operation_run / 'inputs'
    source = read_record(captured_inputs / 'source.json')
    archive_name = source['name']

    if not (Path(archive_name).name == archive_name):
        raise ValueError('Cannot prepare ANTLR: source must name one archive filename')

    if not (
        copy_input(input_path=wheel_pool / archive_name, captured_path=captured_inputs / archive_name)
        == source['sha256']
    ):
        raise ValueError('Cannot prepare ANTLR: pooled source differs from its pinned SHA-256')

    package = read_record(captured_inputs / 'package.json')

    build_inputs = {
        'source_sha256': source['sha256'],
        'source_declaration_sha256': digest(captured_inputs / 'source.json'),
        'backend_lock_sha256': digest(captured_inputs / 'wheelhouse.lock'),
        'backend_project_sha256': digest(captured_inputs / 'intent' / package['project']),
        'recipe_sha256': digest(captured_inputs / 'prepare.py'),
        'wheelhouse_sha256': digest(captured_inputs / 'wheelhouse.pyz'),
        'image': package['base-id'],
    }

    identity = hashlib.sha256(json.dumps(build_inputs, sort_keys=True).encode()).hexdigest()

    write_record(captured_inputs / 'build-inputs.json', build_inputs)
    (captured_inputs / 'build-identity.txt').write_text(identity + '\n')

    try:
        (selected_output, selected_facts) = latest_output(repository_root, 'antlr-prepare', endpoint, 'antlr')
    except NoRetainedOutput:
        (selected_output, selected_facts) = (None, None)

    if (selected_facts is not None) and (selected_facts['build_identity'] == identity):
        with run_lock(repository_root):
            read_record(selected_output)
            prepared_run = selected_facts['prepared_run']

            if not (Path(prepared_run).name == prepared_run):
                raise ValueError('Cannot reuse prepared ANTLR: its result does not name one retained run')

            verify_retained(repository_root / 'tmp' / prepared_run / 'prepared', identity, build_inputs)
            request_path = captured_inputs / 'request.json'

            write_record(request_path, read_record(request_path) | {'dependencies': [selected_output.parent.name]})

            write_record(
                operation_run / 'result.json',
                {'build_identity': identity, 'prepared_run': prepared_run, 'reused': True},
            )

        (captured_inputs / 'reused.txt').write_text('true\n')
    else:
        (captured_inputs / 'reused.txt').write_text('false\n')


def backend(*, repository_root: Path, operation_run: Path, wheel_pool: Path) -> None:
    """Use Wheelhouse's exact backend selection and shared artifact projection."""
    export_wheels(repository_root=repository_root, run_directory=operation_run, wheel_pool=wheel_pool)
    captured_inputs = operation_run / 'inputs'
    selection = read_record(captured_inputs / 'checked.json')['artifact_entries']

    write_record(captured_inputs / 'backend-destinations.json', wheel_destinations(selection, '/stage/wheels'))


def seal(operation_run: Path) -> None:
    """Attach admitted build provenance to the recipe's scientific output."""
    captured_inputs = operation_run / 'inputs'
    prepared = captured_inputs / 'scratch/prepared'
    receipt = read_record(prepared / 'build.json')
    package = read_record(captured_inputs / 'package.json')
    source = read_record(captured_inputs / 'source.json')
    build_inputs = read_record(captured_inputs / 'build-inputs.json')
    identity = (captured_inputs / 'build-identity.txt').read_text().strip()
    retained_inputs = prepared / 'inputs'

    retained_inputs.mkdir()

    input_paths = [
        captured_inputs / 'source.json',
        captured_inputs / 'intent' / package['project'],
        captured_inputs / 'wheelhouse.lock',
        captured_inputs / 'prepare.py',
        captured_inputs / source['name'],
        captured_inputs / 'scratch/build-install.txt',
    ]

    receipt['inputs'] = {
        input_path.name: copy_input(input_path=input_path, captured_path=retained_inputs / input_path.name)
        for input_path in input_paths
    }

    receipt.update(
        image=package['base-id'],
        source=source,
        wheelhouse_sha256=build_inputs['wheelhouse_sha256'],
        build_identity=identity,
        build_inputs=build_inputs,
    )

    write_record(prepared / 'build.json', receipt)
    verify_retained(prepared, identity, build_inputs)
    prepared.rename(operation_run / 'prepared')

    write_record(
        operation_run / 'result.json',
        {
            'build_identity': identity,
            'prepared_run': operation_run.name.removesuffix('.in-progress'),
            'reused': False,
        },
    )


def acquired(*, operation_run: Path, wheel_pool: Path) -> None:
    """Publish domain identities only after both acquisition workers settled."""
    source = read_record(operation_run / 'inputs/source.json')

    if not (digest(wheel_pool / source['name']) == source['sha256']):
        raise ValueError('Cannot publish ANTLR acquisition: pooled source differs from its captured declaration')

    write_record(
        operation_run / 'result.json',
        {'source': source, 'backend': read_record(operation_run / 'logs/backend.json')}
    )


def main() -> None:
    """Project a named phase of the fixed ANTLR recipe without running workers."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument('phase', choices=('capture', 'prepare', 'backend', 'seal', 'acquired'))
    parser.add_argument('repository_root', type=Path)
    parser.add_argument('operation_run', type=Path)
    parser.add_argument('--pool', type=Path)
    parser.add_argument('--endpoint')
    options = parser.parse_args()

    if options.phase == 'capture':
        capture_source(repository_root=options.repository_root, operation_run=options.operation_run)
    elif options.phase == 'prepare':
        preparation(
            repository_root=options.repository_root,
            operation_run=options.operation_run,
            wheel_pool=options.pool,
            endpoint=options.endpoint,
        )
    elif options.phase == 'backend':
        backend(repository_root=options.repository_root, operation_run=options.operation_run, wheel_pool=options.pool)
    elif options.phase == 'acquired':
        acquired(operation_run=options.operation_run, wheel_pool=options.pool)
    else:
        seal(options.operation_run)


if __name__ == '__main__':
    main()
