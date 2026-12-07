#!/usr/bin/env bash
# Chef's scientific sequence: cold/warm inference, a real SDK runner, ordered
# manual batches, then the published reply checks. Shared ownership spans all.
set -euo pipefail
[[ $# == 3 ]] || exit 2
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
endpoint=$1 deployment=$2 image_profile=$3
bundle=${HUB_RELEASE_ROOT:?Run through make}
export NMR_SELECTED_DOCKER_ENDPOINT=$endpoint
source "$bundle/tools/container_operation.sh"
source "$bundle/tools/deployment.sh"
source "$bundle/tools/image_build.sh"
operation_begin "$root" test "$image_profile/model" tests.json
run=$operation_record_run
operation_call --controller 'capture model qualification source' untimed stdio \
    bash -c 'trap "" HUP INT TERM; umask 022; exec "$@"' bash \
    python3 -I -S -B "$bundle/hub/image_build.py" source "$root" "$run"
source_root=$run/inputs/repository
export HUB_RELEASE_ROOT=$run/inputs/hub
export PYTHONPATH=$source_root:$run/inputs/hub
operation_call 'select model deployment' 30 stdio python3 -B -m make.deployment \
    compose-argv "$source_root" "$deployment" "$run/inputs/compose.argv" --extra-file compose/test-model.yaml
mapfile -d '' -t composition < "$run/inputs/compose.argv"
operation_call 'render model qualification' 30 stdio "${engine[@]}" "${composition[@]}" config --format json \
    > "$run/inputs/rendered.json" 2> "$run/logs/compose.log"
image_select_deployment
operation_call 'select model images' 30 stdio python3 -B -c '
import json, sys
from pathlib import Path
from hub.deployment import write_argv
composition = json.loads(Path(sys.argv[1]).read_text())
write_argv(Path(sys.argv[2]), [composition["services"][role]["image"] for role in ("worker", "manual")])
' "$run/inputs/rendered.json" "$run/inputs/model-images.argv"
mapfile -d '' -t images < "$run/inputs/model-images.argv"
deployment_images "$run/inputs/model-images.jsonl" "${images[@]}"
operation_call 'project Chef model phases' 30 stdio python3 -B -m make.deployment \
    model-probes "$run/inputs/rendered.json" "$run" "$image_profile"
mapfile -d '' -t checkpoint_volumes < "$run/inputs/cold.volumes"
for checkpoint_volume in "${checkpoint_volumes[@]}"; do
    operation_metadata "$run/inputs/checkpoint-volume.json" volume inspect --format '{{json .Name}}' "$checkpoint_volume"
done
mapfile -d '' -t cold_options < "$run/inputs/cold.options"
mapfile -d '' -t cold_grants < "$run/inputs/cold.grants"
mapfile -d '' -t cold_image < "$run/inputs/cold.image"
mapfile -d '' -t cold_application < "$run/inputs/cold.application"
operation_run untimed --pull never --network none --user "${cold_options[1]}" \
    "${cold_grants[@]}" "${cold_image[0]}" "${cold_application[@]}"
mapfile -d '' -t runner_options < "$run/inputs/runner.options"
mapfile -d '' -t runner_grants < "$run/inputs/runner.grants"
mapfile -d '' -t runner_application < "$run/inputs/runner.application"
# The Engine creates and seeds this anonymous socket volume from the runner
# image. The common owner removes it only with the owned test containers.
operation_create --pull never --network none --user "${runner_options[1]}" \
    "${runner_grants[@]}" --mount type=volume,destination=/run/runner \
    "${cold_image[0]}" "${runner_application[@]}"
runner_container=$operation_container
operation_call 'start scientific SDK runner' 30 stdio "${engine[@]}" start "$runner_container" \
    > "$run/logs/runner-start.log" 2>&1
mapfile -d '' -t manual_options < "$run/inputs/manual.options"
mapfile -d '' -t manual_grants < "$run/inputs/manual.grants"
mapfile -d '' -t manual_image < "$run/inputs/manual.image"
mapfile -d '' -t manual_application < "$run/inputs/manual.application"
operation_run untimed --pull never --network none --user "${manual_options[1]}" \
    "${manual_grants[@]}" --volumes-from "$runner_container:ro" \
    "${manual_image[0]}" "${manual_application[@]}"
# The owner has joined this phase and retained its private stdout. Stream that
# exact output without granting the scientific worker access to host logs.
exec {manual_replies}<"$operation_log_directory/stdout.log"
mapfile -d '' -t verify_options < "$run/inputs/verify.options"
mapfile -d '' -t verify_grants < "$run/inputs/verify.grants"
mapfile -d '' -t verify_application < "$run/inputs/verify.application"
operation_run --stdin "$manual_replies" untimed --pull never --network none --user "${verify_options[1]}" \
    "${verify_grants[@]}" "${cold_image[0]}" "${verify_application[@]}"
exec {manual_replies}<&-
operation_call 'record qualified Chef images' 30 stdio python3 -B -c '
from pathlib import Path
import sys
from hub.work import read_record, write_record
run = Path(sys.argv[1])
services = read_record(run / "inputs/image-selection/deployment.json")["services"]
write_record(run / "tests.json", {
    "phases": ["cold-warm", "sdk-ordered-batches", "reply-validation"],
    "images": [{"profile": services[role]["profile"], "id": services[role]["image"]} for role in ("manual", "worker")],
})
' "$run"
