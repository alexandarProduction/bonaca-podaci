#!/usr/bin/env bash
# objavi.sh <folder> <grana> <poruka>: stavi folder na granu, bez istorije, da repozitorijum ne raste svakog dana
set -euo pipefail
cd "$1"
git init -q -b "$2"
git add -A
git -c user.name='github-actions[bot]' -c user.email='41898282+github-actions[bot]@users.noreply.github.com' commit -q -m "$3"
for i in 1 2 3; do
  git push -q -f "https://x-access-token:${GH_TOKEN}@github.com/${GITHUB_REPOSITORY}.git" "$2" && exit 0
  sleep $((i * 10))
done
exit 1
