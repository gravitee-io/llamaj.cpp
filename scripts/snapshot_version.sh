#!/usr/bin/env bash
#
# Copyright © 2015 The Gravitee team (http://gravitee.io)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

set -euo pipefail

cd "$HOME_DIR/llamaj.cpp/"

for platform in linux macosx; do
  if [[ ! -d "target/generated-sources/io/gravitee/llama/cpp/${platform}" ]]; then
    echo "Missing the ${platform} jextract bindings in target/generated-sources." >&2
    exit 1
  fi
done
CURRENT_VERSION=$(mvn help:evaluate -Dexpression=project.version -q -DforceStdout)

if [[ "$CURRENT_VERSION" == *-SNAPSHOT ]]; then
  SNAPSHOT_VERSION="$CURRENT_VERSION"
else
  RECOMMENDED_BUMP=$(conventional-recommended-bump -p conventionalcommits --quiet)
  NEXT_VERSION=$(semver "$CURRENT_VERSION" -i "$RECOMMENDED_BUMP")
  CLEAN_BRANCH_NAME=$(echo "$CIRCLE_BRANCH" | sed -E 's/[^a-zA-Z0-9]+/-/g; s/-$//')
  SNAPSHOT_VERSION="${NEXT_VERSION}-${CLEAN_BRANCH_NAME}-SNAPSHOT"
  mvn versions:set -DgenerateBackupPoms=false -DnewVersion="$SNAPSHOT_VERSION"
fi

echo "snapshot version: $SNAPSHOT_VERSION"
echo "export SNAPSHOT_VERSION=$SNAPSHOT_VERSION" >> "$BASH_ENV"
