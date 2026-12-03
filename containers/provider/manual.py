"""Send JSON batches on stdin and receive ordered batch replies on stdout."""

import argparse
import asyncio
from functools import partial
import json
import pathlib
import sys
import tomllib

from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.diagnostic_text import configure_logging, DEFAULT_LOG_LEVEL
from provider_core.startup_file import read_startup_file

if __package__:
    from model.wire import request_defaults
    from .provider import open_provider
else:
    from wire import request_defaults
    from provider import open_provider


async def main(*, config: pathlib.Path) -> None:
    """Read one JSON batch per line; keep the loaded model until stdin closes."""

    config = config.absolute()
    deployment = tomllib.loads(read_startup_file(config, maximum_bytes=65536).decode("utf-8"))
    reporting = ReportingSettings.from_config(deployment)

    configure_logging(reporting.logging_level_name, namespaces=reporting.logging_namespaces)

    async with open_provider(deployment, load_reporting=partial(ReportingSettings.load, config)) as provider:
        call = provider.inference.binding

        for line in sys.stdin:
            batch_document = json.loads(line)

            for request_document in batch_document["requests"]:
                for (name, value) in request_defaults(provider.offering).items():
                    request_document.setdefault(name, value)

            batch = call.input_codec.decode(json.dumps(batch_document).encode())

            batch_result = await provider.inference(scientific_input=batch)

            # This CLI replies on stdout, one JSON line per input request
            # Flush each reply so a piped client need not wait for the buffer to fill
            print(call.result_codec.encode(batch_result).decode(), flush=True)


if __name__ == "__main__":
    configure_logging(DEFAULT_LOG_LEVEL)
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--config", required=True, type=pathlib.Path)
    args = vars(parser.parse_args())

    asyncio.run(main(**args))
