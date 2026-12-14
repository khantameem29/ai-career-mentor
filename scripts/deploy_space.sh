#!/usr/bin/env bash
# Deploy the committed code to a Hugging Face Space (Docker SDK).
#
#   scripts/deploy_space.sh <hf-username> [space-name] [--dry-run]
#
# The Space gets one clean commit of the current HEAD: the README gains the Space
# config header, screenshots are linked from GitHub instead of uploaded (Spaces
# reject plain binary files), and nothing else changes.
set -euo pipefail

HF_USER="${1:?usage: deploy_space.sh <hf-username> [space-name] [--dry-run]}"
SPACE="${2:-ai-career-mentor}"
DRY_RUN="${3:-}"
GITHUB_RAW="https://raw.githubusercontent.com/khantameem29/ai-career-mentor/main"

ROOT="$(git rev-parse --show-toplevel)"
SHA="$(git -C "$ROOT" rev-parse --short HEAD)"
OUT="$(mktemp -d)"

git -C "$ROOT" archive HEAD | tar -x -C "$OUT"
rm -rf "$OUT/docs"

{
  cat <<'YAML'
---
title: AI Career Mentor
emoji: 🎯
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
short_description: Resume skill-gap analysis and learning plans with RAG
---

YAML
  sed "s#(docs/#(${GITHUB_RAW}/docs/#g" "$ROOT/README.md"
} > "$OUT/README.md"

cd "$OUT"
git init -q -b main
git add -A
git -c user.name="$(git -C "$ROOT" config user.name)" \
    -c user.email="$(git -C "$ROOT" config user.email)" \
    commit -q -m "Deploy ${SHA}"

if [ "$DRY_RUN" = "--dry-run" ]; then
  echo "Dry run: deploy commit prepared in $OUT"
  git log --format='%h %an <%ae> | %s'
  exit 0
fi

git push --force "https://huggingface.co/spaces/${HF_USER}/${SPACE}" main
echo "Pushed. Build logs: https://huggingface.co/spaces/${HF_USER}/${SPACE}?logs=build"
