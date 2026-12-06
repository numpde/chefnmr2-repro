#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
manual_configuration=false
if [[ ${1-} == manual/config ]]; then
    manual_configuration=true
    set -- config "${@:2}"
fi
source "${HUB_RELEASE_ROOT:?Run through make}/tools/deployment.sh"
deployment_compose_argv() {
    local root=$1 deployment=$2 output=$3
    local -a configuration_flags=(--api)
    if "$manual_configuration"; then configuration_flags=(); fi
    deployment_plan python3 -B -m make.deployment compose-argv \
        "$root" "$deployment" "$output" "${configuration_flags[@]}"
}

deployment_admit() {
    local root=$1 rendered=$2 run=$3 endpoint=$4 revision=$5
    local -a images=()
    # Chef has no source-capacity duty. Admit all selected image identities and
    # then the exact current provider config before generic inventory/stop.
    deployment_plan python3 -B -m make.deployment images "$rendered" "$run/inputs/images.argv"
    mapfile -d '' -t images < "$run/inputs/images.argv"
    deployment_images "$run/inputs/images.jsonl" "${images[@]}"
    deployment_plan python3 -B -m make.deployment config-probe \
        "$rendered" "$run/inputs/images.argv" "$run/inputs/images.jsonl" "$run/inputs/config"
    deployment_probe config
}

deployment_run "$root" "$@"
