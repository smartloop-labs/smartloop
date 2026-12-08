#!/usr/bin/env bash
# Package the llama.cpp Rust bindings (llama-cpp-sys-2 + llama-cpp-2) from a
# pinned commit for smartloop's own crate registry (dl.smartloop.ai/crates/).
#
# Used when smartloop needs a llama.cpp newer than any llama-cpp-2 release on
# crates.io, e.g. for a new model architecture. The crates keep their names and
# get a pre-release version naming the source, so Cargo.toml pins them with
#     llama-cpp-2 = { version = "=0.1.162-pr1202.125e891", registry = "smartloop" }
# and drops back to crates.io once upstream releases.
#
#   packaging/llama-cpp/package.sh [OUT_DIR]
#
# Env: BINDINGS_REPO, BINDINGS_REV (full commit), SUFFIX (pre-release tag),
#      LLAMA_CPP_REV (full ggml-org/llama.cpp commit to put in the bindings in
#      place of their own submodule; empty keeps theirs),
#      VERIFY=0 to skip `cargo package`'s build check (it compiles llama.cpp).
# Writes OUT_DIR/<crate>-<version>.crate and OUT_DIR/version.
set -euo pipefail

# Default: utilityai/llama-cpp-rs PR #1202 (bindings for llama.cpp v1.1.0,
# which adds Inkling 2), on llama.cpp 218c576 (Dec 8, 2026: Qwen4, `qwen4exp`,
# with its fused-QKV fix). llama.h and mtmd.h match v1.1.0's API.
BINDINGS_REPO=${BINDINGS_REPO:-https://github.com/ocavue-forks/llama-cpp-rs}
BINDINGS_REV=${BINDINGS_REV:-125e89165384bdb52c1ba37aa026e9cf3410bc4d}
LLAMA_CPP_REPO=${LLAMA_CPP_REPO:-https://github.com/ggml-org/llama.cpp}
LLAMA_CPP_REV=${LLAMA_CPP_REV-218c576c89c83293a58d2d6169a93c0ec39c8b1a}
SUFFIX=${SUFFIX:-pr1202.${BINDINGS_REV:0:7}${LLAMA_CPP_REV:+.llama.${LLAMA_CPP_REV:0:7}}}
VERIFY=${VERIFY:-1}

export CARGO_REGISTRIES_SMARTLOOP_INDEX=${CARGO_REGISTRIES_SMARTLOOP_INDEX:-sparse+https://dl.smartloop.ai/crates/}
OUT=$(mkdir -p "${1:-target/llama-cpp}" && cd "${1:-target/llama-cpp}" && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

echo "=== llama-cpp-rs $BINDINGS_REV from $BINDINGS_REPO ==="
git -C "$WORK" init -q src
cd "$WORK/src"
git remote add origin "$BINDINGS_REPO"
git fetch -q --depth 1 origin "$BINDINGS_REV"
git checkout -q FETCH_HEAD
git submodule update -q --init --depth 1 --recursive llama-cpp-sys-2/llama.cpp
if [ -n "$LLAMA_CPP_REV" ]; then
    git -C llama-cpp-sys-2/llama.cpp fetch -q --depth 1 "$LLAMA_CPP_REPO" "$LLAMA_CPP_REV"
    git -C llama-cpp-sys-2/llama.cpp checkout -q FETCH_HEAD
fi
echo "  llama.cpp $(git -C llama-cpp-sys-2/llama.cpp describe --tags --always 2>/dev/null || git -C llama-cpp-sys-2/llama.cpp rev-parse --short HEAD)"

BASE=$(sed -n 's/^version = "\(.*\)"/\1/p' llama-cpp-2/Cargo.toml | head -1)
VERSION="$BASE-$SUFFIX"
echo "  version $VERSION"

# Both crates move to the pre-release version, and llama-cpp-2 pins exactly
# the llama-cpp-sys-2 built with it.
python3 - "$VERSION" <<'PY'
import re, sys
version = sys.argv[1]
def edit(path, *subs):
    text = open(path).read()
    for pattern, repl in subs:
        text, n = re.subn(pattern, repl, text, count=1, flags=re.M)
        if n != 1:
            sys.exit(f"{path}: no match for {pattern}")
    open(path, "w").write(text)
edit("llama-cpp-sys-2/Cargo.toml", (r'^version = ".*"$', f'version = "{version}"'))
edit("llama-cpp-2/Cargo.toml", (r'^version = ".*"$', f'version = "{version}"'))
# Every llama-cpp-sys-2 dependency line (normal and target-specific).
path = "llama-cpp-2/Cargo.toml"
text = open(path).read()
text, n = re.subn(r'(llama-cpp-sys-2 = \{ path = "\.\./llama-cpp-sys-2", version = ")[^"]*"', rf'\g<1>={version}", registry = "smartloop"', text)
if not n:
    sys.exit(f"{path}: no llama-cpp-sys-2 dependency")
open(path, "w").write(text)
# Only the two published crates stay in the workspace: the examples ask for a
# release llama-cpp-2, which a pre-release version doesn't satisfy.
edit("Cargo.toml", (r'^members = \[[^\]]*\]', 'members = ["llama-cpp-sys-2", "llama-cpp-2"]'))
PY
grep -q "^version = \"$VERSION\"" llama-cpp-sys-2/Cargo.toml
grep -q "version = \"=$VERSION\", registry = \"smartloop\"" llama-cpp-2/Cargo.toml
cargo update -q --workspace

args=(--registry smartloop --allow-dirty -p llama-cpp-sys-2 -p llama-cpp-2)
[ "$VERIFY" = 1 ] || args+=(--no-verify)
# llama.cpp's vendored cpp-httplib looks for OpenSSL, which only its tools use.
CMAKE_DISABLE_FIND_PACKAGE_OpenSSL=TRUE cargo package "${args[@]}"

for crate in llama-cpp-sys-2 llama-cpp-2; do
    cp "target/package/$crate-$VERSION.crate" "$OUT/"
    # The index line needs this crate's metadata; keep it beside the archive.
    cargo metadata --no-deps --format-version 1 --locked \
        | python3 -c "import json,sys; m=json.load(sys.stdin); print(json.dumps({'packages':[p for p in m['packages'] if p['name']=='$crate']}))" \
        > "$OUT/$crate-$VERSION.json"
done
echo "$VERSION" > "$OUT/version"
echo "[ok] $OUT: llama-cpp-sys-2 and llama-cpp-2 $VERSION"
