"""Declare the inference operation in both containers; load science only in the worker."""

import hashlib
import json
import logging
import os
import pathlib
from contextlib import contextmanager, ExitStack
from glob import glob
from typing import TYPE_CHECKING

from nmr_diagnostics import DiagnosticError, Sensitive, Sensitivity, sensitivity, snapshot
import provider_core.scientific as sdk
from provider_core.validation.errors import ValueRejected

if __package__:
    from .wire import ElucidationBatch, ElucidationBatchResult, ElucidationResult, ModelFailure
else:
    from wire import ElucidationBatch, ElucidationBatchResult, ElucidationResult, ModelFailure

if TYPE_CHECKING:
    from chefnmr2.infer import ChefNMR2

log = logging.getLogger(__name__)


class MissingSanitizationReceipt(DiagnosticError, FileNotFoundError):
    """Keep missing-file handling when a checkpoint's receipt is absent."""


def expand_checkpoint_dirs(patterns):
    for pattern in patterns:
        yield from map(pathlib.Path, sorted(glob(pattern)))


@contextmanager
def verified_weights(path, companions=()):
    """Verify selected checkpoint inputs and retain those exact files for loading."""
    path = pathlib.Path(path)
    paths = [path, *(pathlib.Path(companion) for companion in companions)]
    marker = path.with_name(path.name + ".sanitized.json")
    checkpoint = Sensitive(str(path), Sensitivity.OPERATOR)

    with ExitStack() as opened:
        try:
            receipt_stream = opened.enter_context(marker.open())
        except FileNotFoundError as error:
            raise MissingSanitizationReceipt(
                t"Cannot load {checkpoint=}: its sanitization receipt is missing; run make weights/sanitize."
            ) from error

        receipt = json.load(receipt_stream)

        required_schema = 1

        if receipt["schema"] != required_schema:
            receipt_schema = Sensitive(receipt["schema"], Sensitivity.OPERATOR)
            expected_schema = Sensitive(required_schema, Sensitivity.PUBLIC)
            raise ValueRejected(t"Cannot load {checkpoint=}: sanitization receipt {receipt_schema=} must match {expected_schema=}.")

        required_policy = "torch-weights-only-v1"

        if receipt["policy"] != required_policy:
            receipt_policy = Sensitive(receipt["policy"], Sensitivity.OPERATOR)
            expected_policy = Sensitive(required_policy, Sensitivity.PUBLIC)
            raise ValueRejected(t"Cannot load {checkpoint=}: sanitization receipt {receipt_policy=} must match {expected_policy=}.")

        required_files = {item.name for item in paths}

        if not required_files.issubset(receipt["files"]):
            selected_files = Sensitive(tuple(sorted(required_files)), Sensitivity.OPERATOR)
            receipt_files = Sensitive(tuple(receipt["files"]), Sensitivity.OPERATOR)
            raise ValueRejected(t"Cannot load {checkpoint=}: sanitization receipt does not cover the selected files; {selected_files=}, {receipt_files=}.")

        streams = {item: opened.enter_context(item.open("rb")) for item in paths}

        for (item, stream) in streams.items():
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            recorded_digest = receipt["files"][item.name]

            if digest != recorded_digest:
                checkpoint_file = Sensitive(str(item), Sensitivity.OPERATOR)
                observed_sha256 = Sensitive(digest, Sensitivity.OPERATOR)
                receipt_sha256 = Sensitive(recorded_digest, Sensitivity.OPERATOR)
                raise ValueRejected(
                    t"Cannot load {checkpoint_file=}: its digest differs from the sanitization receipt; {observed_sha256=}, {receipt_sha256=}."
                )

            stream.seek(0)

        # Managed writers invalidate the receipt before replacing covered files.
        # Recheck after opening and hashing; the retained descriptors then stay fixed.
        if not os.path.samestat(os.fstat(receipt_stream.fileno()), marker.stat()):
            raise ValueRejected(t"Cannot load {checkpoint=}: sanitization changed while opening the checkpoint.")

        yield streams


class Inference(sdk.Contribution):
    def __init__(self, *, checkpoint_dirs: list[str], device: str, parameter_dtype: str, recon_workers: int) -> None:
        super().__init__()

        minimum_workers = 1

        if recon_workers < minimum_workers:
            requested_workers = Sensitive(recon_workers, Sensitivity.OPERATOR)
            required_workers = Sensitive(minimum_workers, Sensitivity.PUBLIC)
            raise ValueRejected(t"Cannot initialize ChefNMR2: its owned reconstruction pool needs {requested_workers=} to be at least {required_workers=}.")

        supported_dtypes = ("float32", "bfloat16")

        if parameter_dtype not in supported_dtypes:
            requested_dtype = Sensitive(parameter_dtype, Sensitivity.OPERATOR)
            accepted_dtypes = Sensitive(supported_dtypes, Sensitivity.PUBLIC)
            raise ValueRejected(t"Cannot initialize ChefNMR2: {requested_dtype=} must be one of {accepted_dtypes=}.")

        self.parameter_dtype = parameter_dtype
        self.checkpoint_dirs = checkpoint_dirs
        self.device = device
        self.recon_workers = recon_workers
        self.model: ChefNMR2 | None = None

    def initialize(self, *, assets: sdk.AssetAccess) -> None:
        """Load the checkpoints before the SDK acknowledges model readiness."""

        with ExitStack() as opened:
            checkpoints = []

            for directory in expand_checkpoint_dirs(self.checkpoint_dirs):
                (weights, config) = (directory / "model.pt", directory / "config.yaml")
                streams = opened.enter_context(verified_weights(weights, companions=(config,)))

                checkpoints.append((directory.name, streams[weights], streams[config]))

            log.info(f"Loading {len(checkpoints)=} on {self.device=} with {self.parameter_dtype=} and {self.recon_workers=}")
            import torch
            from chefnmr2.infer import ChefNMR2

            self.model = ChefNMR2(
                checkpoints,
                device=self.device,
                parameter_dtype=getattr(torch, self.parameter_dtype),
                recon_workers=self.recon_workers,
            )

        log.info("Model ready")

    @sdk.operation()
    def elucidate_batch(self, *, batch: ElucidationBatch) -> ElucidationBatchResult:
        """Run entries sequentially and retain each result or frozen model failure."""
        from chefnmr2.infer import Peaks

        replies = []

        for (index, elucidation) in enumerate(batch.requests):
            log.info(f"Starting batch entry {index=} with {elucidation.n_samples=} and {elucidation.seed=}")

            # Each entry has its own diagnostic origin, including equal inputs.
            # Source access still comes from the SDK's admitted participant.
            with sensitivity(Sensitivity.INPUT, independent=True):
                try:
                    elucidation_result = self.model.elucidate(
                        Peaks(c=elucidation.peaks.c, h=elucidation.peaks.h),
                        formula=elucidation.formula,
                        n_samples=elucidation.n_samples,
                        seed=elucidation.seed,
                    )

                    elucidation_reply = ElucidationResult(**elucidation_result)
                except Exception as error:
                    # Freeze before this exception's frames retire. The SDK admits
                    # diagnostic bytes; the Attempt owner selects API/log views.
                    elucidation_reply = ModelFailure(diagnostic=snapshot(error))
                else:
                    log.info(f"Batch entry completed: {index=}, {elucidation_reply.n_valid=}, {elucidation_reply.n_samples=}")

            replies.append(elucidation_reply)

        return ElucidationBatchResult(replies=replies)

    def close(self) -> None:
        """Join reconstruction workers before releasing the initialized model."""

        if self.model is not None:
            if self.model.recon_pool is not None:
                log.info("Joining reconstruction workers")
                self.model.recon_pool.shutdown()

            self.model = None

            log.info("Model closed")


inference_method = Inference.elucidate_batch


def construct(*, startup: dict) -> Inference:
    return Inference(**startup)
