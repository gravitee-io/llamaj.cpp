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

GITHUB_API="https://api.github.com/repos/${CIRCLE_PROJECT_USERNAME}/${CIRCLE_PROJECT_REPONAME}"
AUTH_HEADER="Authorization: Bearer ${GITHUB_TOKEN}"
ACCEPT_HEADER="Accept: application/vnd.github+json"

PR_JSON=$(curl -sSf -G \
  -H "$AUTH_HEADER" \
  -H "$ACCEPT_HEADER" \
  --data-urlencode "head=${CIRCLE_PROJECT_USERNAME}:${CIRCLE_BRANCH}" \
  --data-urlencode "state=open" \
  --data-urlencode "per_page=1" \
  "${GITHUB_API}/pulls")

PR_NUMBER=$(echo "$PR_JSON" | jq -r '.[0].number // empty')

if [ -z "$PR_NUMBER" ]; then
  echo "No open PR found for this branch, stopping here."
  exit 0
fi

PR_BODY_VERSION_SECTION="
<!-- Version placeholder -->

---
**Gravitee.io Automatic Deployment**

🚀 A prerelease version of this package has been published on Gravitee's private Azure Artifacts feed, you can:
 - use it directly by updating your project with version: \`${SNAPSHOT_VERSION}\`
<!-- Version placeholder end -->
"

CLEAN_BODY=$(echo "$PR_JSON" | jq -r '.[0].body // ""' | sed '/Version placeholder -->/,/Version placeholder end -->/d')
FINAL_BODY="${CLEAN_BODY}${PR_BODY_VERSION_SECTION}"

curl -sSf -X PATCH \
  -H "$AUTH_HEADER" \
  -H "$ACCEPT_HEADER" \
  "${GITHUB_API}/pulls/${PR_NUMBER}" \
  --data "$(jq -n --arg body "$FINAL_BODY" '{body: $body}')" \
  -o /dev/null

echo "PR #${PR_NUMBER} now advertises ${SNAPSHOT_VERSION}"
