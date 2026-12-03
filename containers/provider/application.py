"""Translate an API job into a ChefNMR2 request, then translate the answer back
into an API result.

Each Session handles one job attempt:

1. Prepare the input. Accept formula/peaks JSON, or ask the interpreter to
   extract them from prose. Add sampling settings from the deployment and
   reserve a place in a batch.
2. Run the calculation. Activate that reservation and await its result.
   Success returns both the observations actually used and ChefNMR2's answer.
3. Clean up. Retire this job's interpreter and batch participation while
   other jobs continue using the shared model.

Distinguish a reported model failure from a worker or transport problem where
no trustworthy result arrived. The latter remains unresolved rather than
being labelled a scientific failure.

The Chef-specific rules here are the input meaning, interpretation, sampling
defaults and public report format. The SDK supplies the machinery for batching,
execution and result delivery.
"""

from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import auto
from functools import partial
from hashlib import sha256
import logging

from nmr_diagnostics import Sensitive, Sensitivity

from provider_core.analysis import AnalysisFailure, AnalysisOutcomeUnresolved, AnalysisSuccess, PreparedAnalysis
from provider_core.attempt_record import ProtectedEvidence
from provider_core.contribution_errors import ErrorCode
from provider_core.failure_collection import FailureCollector
from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.interpreter import InterpretationFailed, InterpretationInputRejected
from provider_core.payload import EncodedPayload, JsonDataclassCodec, PayloadRejected
from provider_core.validation.errors import ValueRejected

if __package__:
    from model.wire import ElucidationRequest, ElucidationResult, ModelFailure, request_defaults
    from .job_input import JobInput, interpret
    from .provider import open_provider
else:
    from wire import ElucidationRequest, ElucidationResult, ModelFailure, request_defaults
    from job_input import JobInput, interpret
    from provider import open_provider


log = logging.getLogger(__name__)
DISPLAY_NAME = "ChefNMR2"
CONSUMER_ID = "chefnmr2"


def requires_interpreter(source: str) -> bool:
    """Keep Chef's JSON-shaped versus prose route in one place."""

    return not source.lstrip().startswith(("{", "["))


def input_pre_start_delay_seconds(interpreter_settings, specification_bytes: bytes) -> float:
    """Wait for prose interpreter capacity, while typed input bypasses it."""
    source = specification_bytes.decode("utf-8")

    if not requires_interpreter(source):
        return 0.0

    return min(service.retry_seconds for service in interpreter_settings.services)


def open_application(deployment, *, clients, interpreter_settings, load_reporting=None):
    """Configure before admission; own model and batch scopes during service."""
    configured_provider = open_provider(deployment, load_reporting=load_reporting)

    @asynccontextmanager
    async def resources():
        async with configured_provider as provider, provider.batches:
            yield (
                provider,
                partial(
                    Session,
                    provider,
                    new_interpreter=interpreter_settings.new_interpreter,
                    load_reporting=load_reporting,
                    diagnostic_secrets=interpreter_settings.diagnostic_secrets,
                ),
                None,
            )

    return resources()


class FailureCode(ErrorCode):
    """Public failure codes declared by the ChefNMR2 application."""

    INVALID_INPUT = auto()
    INTERPRETATION_FAILED = auto()
    MODEL_FAILED = auto()


@dataclass
class ElucidationReport:
    """Expose the actual observations used, including after prose interpretation."""

    input: JobInput
    elucidation: ElucidationResult


class Session:
    """Own one Attempt's input and call while the provider retains the model."""

    def __init__(self, provider, *, new_interpreter, load_reporting=None, diagnostic_secrets=()):
        self.provider = provider
        self.new_interpreter = new_interpreter
        self.reporting = ReportingSettings.load() if load_reporting is None else load_reporting()
        self.diagnostic_secrets = tuple(diagnostic_secrets)
        self.interpreter = None
        self.supplied = None
        self.codec = JsonDataclassCodec(format="chefnmr2.job_input.v1", value_type=JobInput)
        self.prepared = None
        self.participation = None

    async def prepare(self, acknowledged, instructions, *, report_condition):
        """Route JSON directly; interpret prose before allocating scientific work."""

        evidence = ProtectedEvidence(
            "chefnmr2.input_digest.v1",
            sha256(instructions.specification_bytes).hexdigest().encode()
        )

        try:
            source = instructions.specification_text

            # Structured-looking input stays on the JSON path, even if malformed
            if not requires_interpreter(source):
                supplied = self.codec.decode(instructions.specification_bytes)
            else:
                self.interpreter = self.new_interpreter(reporting=self.reporting)

                log.info("Interpreting the job specification")

                supplied = await interpret(
                    self.interpreter,
                    source,
                    codec=self.codec,
                    require_execution=report_condition.require_execution,
                )

                log.info("Job interpretation accepted")
        except PayloadRejected as error:
            return AnalysisFailure(
                code=FailureCode.INVALID_INPUT,
                message="ChefNMR2 could not accept this input.",
                error=error,
                reporting=self.reporting,
                diagnostic_secrets=self.diagnostic_secrets,
            )
        except (InterpretationFailed, InterpretationInputRejected) as error:
            return AnalysisFailure(
                code=FailureCode.INTERPRETATION_FAILED,
                message="The interpreter did not establish a complete formula and peak set. This does not establish that the scientific input is invalid; you can submit explicit formula/peaks JSON.",
                error=error,
                reporting=self.reporting,
                diagnostic_secrets=self.diagnostic_secrets,
            )

        report_condition.require_execution()
        self.supplied = supplied

        elucidation_input = ElucidationRequest(
            formula=supplied.formula,
            peaks=supplied.peaks,
            **request_defaults(self.provider.offering),
        )

        self.participation = await self.provider.batches.prepare(elucidation_input)
        self.prepared = PreparedAnalysis(evidence)

        return self.prepared

    async def execute(self, prepared, *, report_condition):
        """Activate this job in the shared batch; map only its verified entry result."""

        prepared_input_missing = (prepared is None)
        same_prepared_object = (prepared is self.prepared)

        if prepared_input_missing or (not same_prepared_object):
            missing_input = Sensitive(prepared_input_missing, Sensitivity.OPERATOR)
            same_object = Sensitive(same_prepared_object, Sensitivity.OPERATOR)

            raise ValueRejected(t"Cannot execute ChefNMR2: {missing_input=}, {same_object=}; this session requires its unused prepared input.")

        self.prepared = None

        try:
            elucidation_result = await self.participation.execute(require_execution=report_condition.require_execution)
        except Exception as error:
            # An arbitrary worker/transport exception does not establish a public
            # scientific failure. The SDK retains the Attempt without inventing FAIL
            raise AnalysisOutcomeUnresolved("ChefNMR2 did not return a verified result") from error

        if isinstance(elucidation_result, ModelFailure):
            return AnalysisFailure(
                code=FailureCode.MODEL_FAILED,
                message="ChefNMR2 could not complete this input.",
                error=elucidation_result.diagnostic,
                reporting=self.reporting,
                diagnostic_secrets=self.diagnostic_secrets,
            )

        result_codec = JsonDataclassCodec(format="chefnmr2.elucidation_report.v1", value_type=ElucidationReport)

        result = EncodedPayload(
            codec=result_codec,
            value=ElucidationReport(input=self.supplied, elucidation=elucidation_result)
        )

        evidence = ProtectedEvidence("chefnmr2.result_digest.v1", sha256(result.content).hexdigest().encode())

        return AnalysisSuccess(result=result, evidence=evidence)

    async def retire(self):
        """Join this job's participation; siblings retain their shared calculation."""
        self.prepared = None

        failures = FailureCollector(message="ChefNMR2 job resources did not settle")

        with failures.capture():
            if self.interpreter is not None:
                await self.interpreter.retire()

        with failures.capture():
            if self.participation is not None:
                await self.participation.retire()

        failures.raise_if_any()
