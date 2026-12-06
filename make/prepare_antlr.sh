#!/usr/bin/env bash
# The ANTLR recipe chooses two acquisition workers or three offline preparation
# workers. Shared package and operation owners hold the lease and publish once.
set -euo pipefail
[[ $# == 4 ]] || exit 2
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
action=$1 endpoint=$2 pool=$3 route=$4
case $action in acquire|prepare) ;; *) exit 2 ;; esac
bundle=${HUB_RELEASE_ROOT:?Run through make}
export NMR_SELECTED_DOCKER_ENDPOINT=$endpoint PYTHONPATH=$root:$bundle
source "$bundle/tools/package.sh"
source "$bundle/tools/container_operation.sh"
operation_begin --exclusive "$root" "antlr-$action" antlr result.json
run=$operation_record_run
operation_call 'select ANTLR build interpreter' 30 stdio "${engine[@]}" compose \
    --project-directory "$root" --env-file /dev/null -f "$root/compose/images.yaml" config --format json \
    > "$run/inputs/images.json" 2> "$run/logs/images.log"
operation_call 'read ANTLR interpreter identity' 30 stdio python3 -B -c '
import json, sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text())["services"]["python313"]["image"])
' "$run/inputs/images.json" > "$run/inputs/antlr-base.txt"
read -r antlr_base < "$run/inputs/antlr-base.txt"
package_capture check "$root" "$pool" --project builds/antlr/pyproject.toml --base "$antlr_base"
export PYTHONPATH=$root:$run/inputs/hub
package_route=$route
operation_call 'capture ANTLR domain inputs' 30 stdio python3 -B -m make.prepare_antlr capture "$root" "$run"
if [[ $action == acquire ]]; then
    package_worker online "$package_base" true source -B /stage/public_release.py \
        --declaration /stage/source.json --pool /pool
    package_worker online "$package_base" true backend -B /stage/wheelhouse.pyz acquire \
        --lock /stage/wheelhouse.lock --pool /pool
    operation_call 'admit ANTLR acquisition' 30 stdio python3 -B -m make.prepare_antlr \
        acquired "$root" "$run" --pool "$package_pool"
    exit 0
fi
operation_call 'select retained ANTLR preparation' 30 stdio python3 -B -m make.prepare_antlr \
    prepare "$root" "$run" --pool "$package_pool" --endpoint "$endpoint"
read -r reused < "$run/inputs/reused.txt"
if [[ $reused == true ]]; then exit 0; fi
package_check
operation_call 'project exact ANTLR backend' 30 stdio python3 -B -m make.prepare_antlr \
    backend "$root" "$run" --pool "$package_pool"
package_worker offline "$package_base" false installation -B /stage/wheelhouse.pyz check \
    --lock /stage/wheelhouse.lock --pool /pool --requirements /scratch/build-install.txt \
    --destination-map /stage/backend-destinations.json
package_worker offline "$package_base" false prepare -B /stage/prepare.py
operation_call 'admit prepared ANTLR wheel and provenance' 30 stdio python3 -B -m make.prepare_antlr seal "$root" "$run"
