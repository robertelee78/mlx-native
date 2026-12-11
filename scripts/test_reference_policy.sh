#!/usr/bin/env bash
# Exercise the actual gate against tracked files, without model artifacts.
set -euo pipefail

checker="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/check_reference_policy.sh"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/reference-policy.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
output="$tmp/output"
git init -q "$tmp/repo"
cd "$tmp/repo"

# Construct fixture names at runtime so this test obeys the same policy.
peer=$(printf '%s.%s' 'llama' 'cpp')
author=$(printf '%s%s' gger ganov)
license="LICENSE-MIT-$(printf '%s%s' 'llama' 'cpp')"

expect_pass() { # <case>
  if ! bash "$checker" > "$output" 2>&1; then
    echo "FAIL: $1 should pass" >&2
    cat "$output" >&2
    exit 1
  fi
}

expect_fail() { # <case> <diagnostic>
  local status
  if bash "$checker" > "$output" 2>&1; then
    echo "FAIL: $1 should be rejected" >&2
    exit 1
  else
    status=$?
  fi
  if [ "$status" -ne 1 ] || ! grep -F -- "$2" "$output" > /dev/null; then
    echo "FAIL: $1 did not report the expected policy violation" >&2
    cat "$output" >&2
    exit 1
  fi
}

mkdir -p src docs scripts assets .claude _bmad
printf 'the reference implementation\n' > src/lib.rs
# Caps count matching lines, not occurrences on the same line.
printf '%s and %s\n' "$peer" "$author" > README.md
printf '%s\n' "$peer" > AGENTS.md
for path in docs/peer-benchmarks.md "$license" scripts/check_reference_policy.sh \
  .claude/notes.md _bmad/notes.md _bmad-extra.md; do
  printf '%s\n%s\n' "$peer" "$author" > "$path"
done
git add -- .
expect_pass 'clean text and existing sanctioned homes'

# Identical binary contents must be allowed regardless of filename suffix.
for path in assets/model.gguf assets/payload.bin assets/payload.txt; do
  printf 'GGUF\000%s\000%s\n' "$peer" "$author" > "$path"
done
git add -- assets
expect_pass 'tracked binary payloads containing peer names'

# Ordinary text is still covered in sources, docs, tooling, and model paths.
for path in src/lib.rs docs/guide.md scripts/helper.sh assets/text.gguf; do
  for mention in "$peer" "$author" "$(printf '%s_%s' 'LLAMA' 'CPP')"; do
    printf '%s\n' "$mention" > "$path"
    git add -- "$path"
    expect_fail "tracked text in $path" "$path:1:"
  done
  printf 'the reference implementation\n' > "$path"
  git add -- "$path"
done
expect_pass 'clean ordinary text beside binary payloads'

for path in README.md AGENTS.md; do
  printf '%s\n%s\n' "$peer" "$author" > "$path"
  git add -- "$path"
  expect_fail "$path matching-line cap" \
    "POLICY: $path has 2 reference-name mentions (max 1):"
  printf '%s\n' "$peer" > "$path"
  git add -- "$path"
done
expect_pass 'restored one-line caps'

echo "reference policy regression OK"
