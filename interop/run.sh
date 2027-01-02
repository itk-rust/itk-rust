#!/bin/sh
# Builds the command and the comparison runners, then compares them with the
# reference ITK. Needs the packages in interop/requirements.txt.
#
#     interop/run.sh [PYTHON]
set -eu
cd "$(dirname "$0")/.."
python=${1:-python3}
cargo build --release --locked -p itk --bin itk --examples
target=${CARGO_TARGET_DIR:-target}/release
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
failed=

compare() {
    name=$1
    shift
    echo "== $name"
    "$python" -I "interop/$name.py" "$@" || failed="$failed $name"
}

# -I keeps the current directory and the script's own off the import path, so
# the scripts that share common.py add interop/ back themselves.
compare cli "$target/itk" "$work/cli"
compare cli_ops "$target/itk" "$work/cli_ops" 1 32
for runner in "$target"/examples/run_*; do
    [ -x "$runner" ] && [ -f "$runner" ] || continue
    name=${runner##*/run_}
    [ -f "interop/$name.py" ] || continue
    compare "$name" "$runner" "$work/$name"
done

if [ -n "$failed" ]; then
    echo "failed:$failed"
    exit 1
fi
