#!/usr/bin/env bash
# Chef's real manual batch client uses one isolated scientific runner. Shared
# ownership joins both containers and retains streamed replies and private logs.
set -euo pipefail
[[ $# == 2 ]] || exit 2
exec {manual_input}<&0
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
endpoint=$1 deployment=$2
bundle=${HUB_RELEASE_ROOT:?Run through make}
export NMR_SELECTED_DOCKER_ENDPOINT=$endpoint
source "$bundle/tools/container_operation.sh"
operation_begin "$root" test manual manual.json
run=$operation_record_run
operation_call --controller 'capture manual client source' untimed stdio \
    bash -c 'trap "" HUP INT TERM; exec "$@"' bash \
    python3 -I -S -B "$bundle/hub/image_build.py" source "$root" "$run"
source_root=$run/inputs/repository
export HUB_RELEASE_ROOT=$run/inputs/hub
export PYTHONPATH=$source_root:$run/inputs/hub
operation_call 'select manual topology' 30 stdio python3 -B -m make.deployment \
    compose-argv "$source_root" "$deployment" "$run/inputs/compose.argv"
mapfile -d '' -t composition < "$run/inputs/compose.argv"
operation_call 'render manual topology' 30 stdio "${engine[@]}" "${composition[@]}" config --format json \
    > "$run/inputs/compose.json" 2> "$run/logs/compose.log"
operation_call 'select manual client image' 30 stdio python3 -B -c '
import json, sys
from pathlib import Path
composition = json.loads(Path(sys.argv[1]).read_text())
for role in ("manual", "worker"):
    print(composition["services"][role]["image"])
' "$run/inputs/compose.json" > "$run/inputs/manual-image.txt"
mapfile -t manual_references < "$run/inputs/manual-image.txt"
operation_metadata "$run/inputs/manual-image.json" image inspect --format \
    '{"id":{{json .Id}},"user":{{json (index .Config "User")}}}' "${manual_references[0]}"
operation_metadata "$run/inputs/worker-image.json" image inspect --format \
    '{"id":{{json .Id}},"user":{{json (index .Config "User")}}}' "${manual_references[1]}"
operation_call 'project Chef manual grants' 30 stdio python3 -B -m make.deployment \
    manual-probe "$run/inputs/compose.json" "$run"
mapfile -d '' -t borrowed_volumes < "$run/inputs/runner.volumes"
for borrowed_volume in "${borrowed_volumes[@]}"; do
    operation_metadata "$run/inputs/runner-volume.json" volume inspect --format '{{json .Name}}' "$borrowed_volume"
done
mapfile -d '' -t runner_options < "$run/inputs/runner.options"
mapfile -d '' -t runner_grants < "$run/inputs/runner.grants"
mapfile -d '' -t runner_images < "$run/inputs/runner.image"
mapfile -d '' -t runner_application < "$run/inputs/runner.application"
operation_create --pull never --network none --user "${runner_options[1]}" \
    "${runner_grants[@]}" --mount type=volume,destination=/run/runner \
    "${runner_images[0]}" "${runner_application[@]}"
runner_container=$operation_container
operation_call 'start manual scientific runner' 30 stdio "${engine[@]}" start "$runner_container" \
    > "$run/logs/runner-start.log" 2>&1
mapfile -d '' -t manual_options < "$run/inputs/manual.options"
mapfile -d '' -t manual_grants < "$run/inputs/manual.grants"
mapfile -d '' -t manual_images < "$run/inputs/manual.image"
mapfile -d '' -t manual_application < "$run/inputs/manual.application"
operation_run --stdin "$manual_input" untimed --pull never --network none --user "${manual_options[1]}" \
    "${manual_grants[@]}" --volumes-from "$runner_container:ro" "${manual_images[0]}" "${manual_application[@]}"
printf '%s\n' '{"operation":"manual","ordered_client_completed":true}' > "$run/manual.json"
