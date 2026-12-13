"""Frame the public model cases and manual replies as ordered JSON batches."""

import argparse
import json
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    emit = commands.add_parser('emit')

    emit.add_argument('case', type=Path)
    commands.add_parser('collect')
    arguments = parser.parse_args()

    if arguments.action == 'emit':
        for batch in json.loads(arguments.case.read_text())['batches']:
            print(json.dumps(batch))
    else:
        print(json.dumps([json.loads(line) for line in sys.stdin]))


if __name__ == '__main__':
    main()
