# ChefNMR2 for the NMR Hub

Molecular structure inference from a formula and unassigned ¹H/¹³C NMR peaks,
using [ChefNMR2](https://github.com/ml-struct-bio/chefnmr2), packaged as a provider
for the [NMR Hub](https://nmr.dapp32.com).

The provider handles API jobs and delivery through the SDK; the worker owns the
model and checkpoints. They communicate through a private runner socket. Both
have networking disabled: API traffic uses the shared delivery service's Unix
proxy, and prose interpretation uses a separate proxy restricted to
`api.openai.com:443`. Only the provider receives credentials.

## From a clean checkout

Use a Linux host with Git, GNU Make, Bash, Python 3.11+, and Docker with Compose
and Buildx. Run as the non-root checkout owner and select a rootless Docker
context with a local Unix socket. Images target `linux/amd64`. The pinned
submodule requires GitHub SSH access. No SDK checkout or host SDK installation is needed.

Run the following blocks in the same Bash session. Replace `local` with your
Docker context; reuse an existing wheelhouse outside the checkout if available.

```bash
git clone git@github.com:numpde/chefnmr2-repro.git
cd chefnmr2-repro
make upstream/init

CONTEXT=local
WHEELHOUSE="$HOME/.cache/chefnmr2/wheelhouse"
NETWORK_INTERFACE=wlp10s0
mkdir -p "$WHEELHOUSE"
```

`NETWORK_INTERFACE` selects the WLAN used for public source, tool and base
acquisition. Pass it explicitly to online commands. The shared owner binds the
route and selected Docker store; omitted inputs prompt on a terminal. Environment
variables alone do not select a profile, pool, engine or deployment.

**Build the CPU images.** First pull the pinned external images, then acquire
independent Wheelhouse tooling and locked wheel dependencies. Builds run
offline; each subshell stops on failure.

```bash
(
  set -euo pipefail
  make images/acquire DOCKER_CONTEXT="$CONTEXT" NETWORK_INTERFACE="$NETWORK_INTERFACE"

  make packages/tool PROFILE=provider DOCKER_CONTEXT="$CONTEXT" \
      WHEELHOUSE="$WHEELHOUSE" NETWORK_INTERFACE="$NETWORK_INTERFACE"
  for profile in provider worker-cpu weights-sanitize; do
    make packages/acquire PROFILE="$profile" DOCKER_CONTEXT="$CONTEXT" \
        WHEELHOUSE="$WHEELHOUSE" NETWORK_INTERFACE="$NETWORK_INTERFACE"
    make build PROFILE="$profile" DOCKER_CONTEXT="$CONTEXT" \
        WHEELHOUSE="$WHEELHOUSE"
  done
)
```

`Makefile` declares the image namespace. `compose/images.yaml` is the single
image and environment declaration; each `x-package` references the actual project
and complete `wheelhouse.lock`. Shared package/build owners derive the resolver,
installation environment and source capture. Builds require no GPU hardware.

The source-cutover branch carries renamed historical selections. Issue complete
locks with the shared resolver before candidate build/qualification. A released
qualified checkout then uses its issued locks without setup-time re-resolution.
Acquisition verifies artifact hashes, and builds fail on missing inputs or stale
locks. The shared acquisition bootstrap is included in the checkout.

**Prepare checkpoints.** This downloads all ten pinned checkpoints into the
persistent `chefnmr2-weights_checkpoints` Docker volume. The small pinned curl
image is pulled if missing; sanitization and verification run offline.

```bash
(
  set -euo pipefail
  make weights/download DOCKER_CONTEXT="$CONTEXT" NETWORK_INTERFACE="$NETWORK_INTERFACE"
  make weights/sanitize DOCKER_CONTEXT="$CONTEXT"
  make weights/verify DOCKER_CONTEXT="$CONTEXT"
)
```

Use `make weights/watch DOCKER_CONTEXT="$CONTEXT"` in another terminal to watch
an active download. Downloads resume partial files. Sanitization checks pinned
hashes and restricted loading, then writes a receipt covering `model.pt` and
`config.yaml`; these released checkpoints need no rewrite. Model loading checks
the selected checkpoints against those receipts. After replacing checkpoint
files, run sanitization again.

Runtime services inherit the local image tags from `compose/images.yaml`.
The localhost deployment selects `worker-cpu`; `nmr-dapp32-com` selects
`worker-cuda`. Runtime definitions clear the inherited build settings and
never pull images, so the selected images must already exist on the engine.

Each deployment's `provider.toml` owns its `[model]` checkpoint selection and
`parameter_dtype`. Production pins three randomly selected checkpoints (epochs
1149, 1299 and 1349), without an accuracy ranking, and uses `bfloat16`; localhost
uses epoch949 and `float32`. The dtype applies to floating-point parameters and
buffers in every selected model, before moving them to the configured device.
Checkpoint files remain unchanged, and CUDA sampling retains BF16 autocast.

**Test the images.** Manual runs need no API services or credentials. They use
an isolated Compose project, share checkpoints read-only, and retire the model
session when stdin closes. One input line produces one JSON batch reply.

```bash
make test/provider DOCKER_CONTEXT="$CONTEXT"
printf '%s\n' '{"requests":[{"formula":"CH4","peaks":{"h":[[1.0,4,"s"]]}}]}' |
  make manual DEPLOYMENT=localhost DOCKER_CONTEXT="$CONTEXT"
make test/model PROFILE=worker-cpu DEPLOYMENT=localhost DOCKER_CONTEXT="$CONTEXT"
```

The model test checks cold/warm morphine inference requesting ten draws, ordered
SDK batches requesting eight draws per entry, scientific validity and retirement.
Sample budgets apply to the whole ensemble and round up to an equal positive
number of draws per checkpoint. Results and timings
go to stdout, progress goes to stderr, and a failed check returns a nonzero exit
status. The shared operation retains private logs and joins all test workers before
publishing success or failure; uncertain effects remain retained.

**GPU:** CUDA image construction uses the same package and build owner. Device
requests belong to actual execution and deployment. There is no build-time GPU
probe or bypass flag. The Python 3.14/current SDK CUDA intent must be resolved
and scientifically qualified before activation; a renamed historical lock is
not an installed-environment qualification.

Build `worker-cuda` instead of `worker-cpu`; `images/acquire` includes its
Python base. `deployments/nmr-dapp32-com` selects one Ada GPU by UUID and uses
`cuda:0` inside the worker. On another host, select its GPU explicitly. Run
`make test/model PROFILE=worker-cuda DEPLOYMENT=nmr-dapp32-com DOCKER_CONTEXT="$CONTEXT"` to exercise
that deployment's images and device.

## API deployment

`nmr-dapp32-com` targets the public API as `provider:chefnmr2-pa-a`, using system
CA trust. API and interpreter requests use the shared proxy socket.
The shared service owns destination admission, DNS and health checks. It requires
the shared delivery volumes below and its own
installed files under `~/.local/share/nmr/credentials/nmr.dapp32.com/run/chefnmr2-pa-a/`.

`deployments/localhost/config/provider.toml` selects the API endpoint and identity,
model settings, batching and execution limits. Its public configuration directory
is bound read-only at `/config`, separately from credentials. Atomic replacement
of `provider.toml` reaches the next Session's reporting settings; an active Session
keeps its captured settings. Startup clients, interpreter configuration and
process logging thresholds require a controlled restart. Before deployment, provide:

- An already-running local API and shared delivery service, with the external
  proxy/outbox volumes named in [provider.yaml](deployments/localhost/provider.yaml).
  This repository does not provision those services.
- `/home/ra/.local/share/nmr/credentials/nmr.localhost/dev-local/chefnmr2-fw-a/credential.json`
  and `interpreters/provider/openai-chat-completions.d/`, mounted read-only.
  Ordered endpoint TOMLs and their sibling keys stay together in that directory.
  These are the canonical runtime copies; startup does not copy credentials.
  The API credential must match the configured provider identity.
- `secrets/localhost/api-ca.pem`, the local API's public CA certificate.

Keep credentials outside Git. Manual operations load only the science overlay;
the API overlay adds credentials and delivery sockets. Localhost also supplies
its private API CA configuration.

Provision the local runtime files once, preserving the issuer originals. Keep
their ancestor directories operator-owned with mode `0700`; each mounted
endpoint directory belongs to the operator and runtime group with mode `0750`. The SDK requires regular
secret files owned by the provider's effective UID, with mode `0400` or `0600`.
On `fw`'s rootless `science` engine, container UID:GID `65532:65532` maps to host
`165531:165531`; the local copies use mode `0400`. Re-measure that mapping with
`linux-idmap` if the engine or user namespace changes. An operator-owned `0600`
file does not satisfy the SDK's runtime ownership check merely because it is
mounted read-only. Existing credential volumes are retained; the local provider
no longer mounts its old volume. Production uses the same direct-bind layout.

An issuer backup and an installed runtime file serve different purposes. To
rotate an API credential, issue a replacement with a new credential reference,
explicitly install it with the mapped ownership and private mode, recreate the
provider to reload its signer, and verify a signed request. Review pending
outbox dependence before retiring the old credential. Changing the issuer
original does not update the installed file or a running provider. This
migration does not rotate credentials.

Run builds, tests and startup sequentially on the same selected engine. Inspect
the API configuration, test the built images, then start them. Use
`DEPLOYMENT=nmr-dapp32-com` instead for the production deployment.

```bash
make config DEPLOYMENT=localhost DOCKER_CONTEXT="$CONTEXT" &&
make test/provider DOCKER_CONTEXT="$CONTEXT" &&
make test/model PROFILE=worker-cpu DEPLOYMENT=localhost DOCKER_CONTEXT="$CONTEXT" &&
make up DEPLOYMENT=localhost DOCKER_CONTEXT="$CONTEXT" &&
make status DEPLOYMENT=localhost DOCKER_CONTEXT="$CONTEXT"
```

`make up` uses the current local image tags and deployment configuration. Before
stopping any service, it runs the selected provider image with `--check-config`
against the real mounted configuration, signer and interpreter settings. A failed
check leaves the existing provider untouched. Chef accepts formula/peak instructions
and does not stage uploaded source files, so it needs no source-storage probe.
On 2026-12-02, the localhost CPU images were built and started on fw's rootless
`science` engine, and the API accepted the provider's signed Hello. The provider's
credential mounts are read-only; workers receive no credentials or GPU grants.
The operator, provider and binding suites and the isolated real CPU model/SDK
checks passed. No live API Jobs were submitted; ProArt runtime qualification
remains open.

The selected provider image also admits its actual API credential, ordered
interpreter keys and static SDK settings before shutdown. This does not enter
application resources or load a model; resource and model startup can still fail.
Image builds, `up` and `down` hold an exclusive lease on this checkout. Existing
containers must match this checkout and project before either action changes them.

Image builds and dependency operations retain UTC date-first directories under
`tmp/`, with captured inputs, private logs and their actual output receipts.
Build results identify the admitted Bake plan and exact loaded Buildx output;
dependency results retain Wheelhouse responses or the original published lock
hash. Successful output recency orders the profile menu; the configured choices
remain authoritative. Unresolved runs keep their inputs. Cleanup protects the
latest successful output for each operation, engine and profile, unfinished work
and declared dependencies. Other completed inputs expire after seven days;
complete unprotected run directories expire after thirty days. Run
`make tmp/clean` for cleanup, and `make tmp/timer/install` once to install this
checkout's daily user timer. Older layouts remain outside this cleanup's
authority until migrated.

After preflight, startup sends SIGTERM to the exact incumbent and waits without
forcing it. It requires exit code zero before Compose can replace workers.
`make down DEPLOYMENT=localhost DOCKER_CONTEXT="$CONTEXT"` uses the same retirement
gate, stops the selected graph and preserves named volumes. Unconfirmed SDK
retirement leaves the workers intact; unresolved work can keep the command waiting.
Startup never builds or pulls and does not rerun tests. A startup failure returns
its actual state; there is no automatic rollback. Inspect service state and logs before retrying:

```bash
make status DEPLOYMENT=localhost DOCKER_CONTEXT="$CONTEXT" &&
make logs DEPLOYMENT=localhost DOCKER_CONTEXT="$CONTEXT"
```

## Requests and execution

The localhost offering uses eight samples and seed 0. API job input may be JSON
such as `{"formula":"CH4","peaks":{"h":[[1.0,4,"s"]]}}`, or prose such as
`Formula CH4. Proton NMR: 1.0 ppm, integration 4H, singlet.` Attachments are not read.
Structured input is decoded directly; malformed JSON cannot fall back to the
language model. Prose uses the SDK Interpreter with bounded retries and a deadline.
Sampling settings belong to the deployment and cannot be overridden by a job.

Results use `chefnmr2.elucidation_report.v1`: `input` records the formula and peaks
used; `elucidation` contains the scientific output. Inspect `input`: typed
validation does not prove prose was transcribed faithfully. Interpretation failure
is distinct from invalid structured input and does not start inference.

The worker accepts `{"requests": [...]}` and returns position-matched
`{"replies": [...]}` sequentially. A model exception yields a diagnostic for that
entry; later entries still run. The localhost API service holds up to four jobs,
prepares two concurrently and collects up to four entries per batch, waiting at
most 50 ms. Slow delivery retains capacity without rerunning science.

Cancellation removes queued jobs. A dispatched entry may still run, but its
result is not published; sibling results remain independent. A malformed or lost
whole reply retires the shared host without replay. Provider restart does not
resume an existing API Attempt.

The localhost execution policy requests a stop after 60 seconds,
including initialization and the whole batch. The first stop request starts a
10-second grace; unfinished work then triggers worker retirement with separate
cleanup allowances. Unconfirmed retirement is reported, not treated as success.

## Storage and maintenance

| Location | Contents and lifetime |
| --- | --- |
| `$WHEELHOUSE` | Persistent wheels, source archives and independently pinned Wheelhouse; reusable across checkouts and profiles |
| `tmp/YYYYMMDD-HHMMSS-microseconds_operation[.in-progress\|.failed]/` | Captured inputs, private logs and actual outputs; unfinished, selected and dependency-linked runs stay protected; other inputs expire after 7 days and complete runs after 30 days |
| Docker/BuildKit storage | Selected wheel contexts and cached layers; managed by Docker's cache lifecycle |
| Final images | Installed packages; dependency archives are mounted during installation, not copied into the final image |
| `chefnmr2-weights_checkpoints` volume | Persistent checkpoints and preparation receipts |

Bake receives only the role's complete selected wheel set. Host staging uses
hard links where available and otherwise copies selected files. Build steps
mount these inputs read-only and install with
`--no-index --no-deps --require-hashes`; BuildKit may cache those selected bytes.
The shared pool is never sent as a build context. The base image bundles pip,
and the [acquisition bootstrap](make/bootstrap/README.md) includes dependency
source and a pinned pip wheel. ANTLR is prepared separately and installed from
its published wheel.

Locking, image builds and ANTLR preparation require a local rootless Docker
engine so writable operation scratch retains the checkout owner's identity.

The verified host archive selected by [make/bootstrap/release.json](make/bootstrap/release.json)
owns operation records, output suggestions and bounded cleanup. `make tmp/clean`
and the existing daily timer use that archive directly. Model tests and manual
runs remove their isolated Compose projects when they finish.

The selected host archive also owns checkpoint download orchestration, the captured
worker-grant projection and the acquisition CLI. `make weights/download` and
dependency acquisition call those released helpers directly. The local copies
are removed. Host-source updates and runtime SDK wheel upgrades use separate
release pins; changing the host pin does not update running providers.

For dependency changes, edit `builds/<profile>/pyproject.toml`, then run
`make packages/lock` with explicit `PROFILE`, `WHEELHOUSE`, `DOCKER_CONTEXT` and `NETWORK_INTERFACE`.
`make packages/prepare` with the same inputs acquires exact declared SDK, Torch and
prepared dependency wheels before locking when their bytes are missing locally.
Preparation verifies real wheel metadata without resolving dependencies.
Wheelhouse resolves one complete wheel-only lock under the role's pinned Python
interpreter. The SDK wheel is pinned independently in each SDK role; its release
installation locks do not constrain consumer resolution. Acquisition and builds
reject a lock whose recorded declaration digest differs from the current `pyproject.toml`; regenerate it with `make packages/lock`. Normal builds
verify `builds/<profile>/wheelhouse.lock` offline, ask Wheelhouse to render hashed wheel
paths, and install that complete selection without dependency resolution.

Provider composition uses the SDK's standard dataclass batch adapter, typed
input-tool definition and service lifetime runner. The selected scientific
operation owns the request and reply types; Chef retains input interpretation,
sampling defaults, failure classification and public report formats. Service
mode enters batching inside the model lifetime, while the manual client invokes
the operation directly. Successful outcomes retain one codec-produced payload;
the result digest and delivery both use its exact encoded bytes.

Chef owns the shared prepared ANTLR wheel. `make antlr/acquire` obtains the pinned
source and complete locked backend; `make antlr/prepare` builds offline and
retains a private wheel, its extracted metadata and an input/output receipt under
the dated `tmp/*_antlr-prepare/prepared/` output. Repeat preparation verifies the
latest output before reuse and retains its dependency; interrupted preparation
keeps the captured inputs in a protected unfinished run. Preparation selects the
existing Python 3.13.18 backend image independently of the worker interpreter.
Runtime image builds consume the separately published
prepared wheel and do not execute its source backend. The immutable dependency
release is [`dependencies-antlr4-4.9.3-1`](https://github.com/numpde/chefnmr2-repro/releases/tag/dependencies-antlr4-4.9.3-1).
Private candidate locks used to qualify preparation are disposable; runtime locks
record the public release URL and digest.

Prompts and offering text live in `containers/provider/prompts/` and
`containers/provider/about/`; rebuild the provider after editing them.

| Tests | Command |
| --- | --- |
| Host operator workflows and offline deployment parsing (Docker Compose CLI and util-linux `script`; no engine) | `make test/operator` |
| Model binding and checkpoint admission in the built CPU worker image | `make test/unit DOCKER_CONTEXT="$CONTEXT"` |
| Provider behavior with real SDK and controlled science/HTTP | `make test/provider DOCKER_CONTEXT="$CONTEXT"` |
| Real inference and SDK batches on the selected deployment | `make test/model PROFILE=worker-cpu DEPLOYMENT=localhost DOCKER_CONTEXT="$CONTEXT"` |

The operator, unit and provider targets accept `/normative` or `/adversarial`
for one category. `tests/model/` supplies the scientific cases and checker used
by `make test/model`.


The authored infrastructure cutover is source-only until the candidate shared
bootstrap distribution and complete environment locks are qualified. Ordinary
resolution must issue the new locks; no generated resolution was hand-written.
Use `make packages/tool`, `make packages/prepare`, `make packages/lock`,
`make packages/acquire`, `make packages/check` and `make build` with literal
`PROFILE`, `WHEELHOUSE`, `DOCKER_CONTEXT` and (for online actions)
`NETWORK_INTERFACE` selections. `packages/stage` and `packages/apply STAGE=...`
provide review of one exact retained selection. Runtime and numerical acceptance
remain separate from authored-source completion.
