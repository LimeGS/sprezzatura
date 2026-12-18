#!/usr/bin/env bash
set -euo pipefail
runner=tools/qualification/operation_history.sh
revision=b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd
export PYTHON="${1:-python3.12}"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export TMPDIR="$tmp"

for module in operation_science operation_research; do
    git --no-replace-objects cat-file blob "$revision:tools/qualification/$module.py" > "$tmp/expected"
    bash "$runner" source "$module" | cmp "$tmp/expected" -
done
for module in chart_reference correction_reference geometry_reference native_fibres; do
    git --no-replace-objects cat-file blob "$revision:tests/integration/$module.py" > "$tmp/expected"
    bash "$runner" source "$module" | cmp "$tmp/expected" -
done
if bash "$runner" chart ./candidate 2>"$tmp/error"; then exit 1; fi
grep -q 'absolute candidate executable' "$tmp/error"
if bash "$runner" fibres /bin/true; then exit 1; fi
if bash "$runner" chart /bin/true --help; then exit 1; fi
if bash "$runner" source ../repo/sources; then exit 1; fi
if bash "$runner" science relative.json 2>"$tmp/error"; then exit 1; fi
grep -q 'absolute output' "$tmp/error"

# A new checkout of the runner with no archive objects must fail closed.
git init -q --template= "$tmp/empty"
mkdir -p "$tmp/empty/tools/qualification"
cp "$runner" "$tmp/empty/$runner"
if bash "$tmp/empty/$runner" unit 2>"$tmp/error"; then exit 1; fi
grep -q "$revision" "$tmp/error"

# The selected Git object must also match the independent SHA-256 pin.
git rev-parse --path-format=absolute --git-path objects > "$tmp/empty/.git/objects/info/alternates"
sed 's/^382cbaaa/00000000/' "$runner" > "$tmp/empty/$runner"
if bash "$tmp/empty/$runner" source operation_science >"$tmp/error" 2>&1; then exit 1; fi
grep -q 'operation_science.py' "$tmp/error"
sed 's/^90be8690/00000000/' "$runner" > "$tmp/empty/$runner"
if bash "$tmp/empty/$runner" source native_fibres >"$tmp/error" 2>&1; then exit 1; fi
grep -q 'native_fibres.py' "$tmp/error"

# A permutation still has 60 unique comparators with valid function names.
cp "$runner" "$tmp/empty/$runner"
mkdir "$tmp/empty/records"
checks=records/operation-checks.json
jq '.["wf.calibrate_spiral"] as $a | .["wf.calibrate_spiral"] = .["wf.cut_range"] | .["wf.cut_range"] = $a' \
    "$checks" > "$tmp/empty/$checks"
if bash "$tmp/empty/$runner" source operation_science >"$tmp/error" 2>&1; then exit 1; fi
grep -q 'Active records/operation-checks.json differs' "$tmp/error"
cp "$checks" "$tmp/empty/$checks"

# An optional second interpreter supplies the real reference wheels.
if [[ $# == 2 ]]; then
    SCIENCE_PYTHON=$2 bash "$runner" science "$tmp/report.json" --help >"$tmp/help" 2>"$tmp/audit"
    grep -q -- '--isolate-groups' "$tmp/help"
    jq -es 'map(.name) == ["winding-field-cli", "winding-field"]' "$tmp/audit" >/dev/null
    [[ ! -e $tmp/report.json ]]
    "$PYTHON" -IB -m venv --without-pip "$tmp/overlay"
    overlay="$tmp/overlay/bin/python"
    overlay_site=$("$overlay" -IB -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    "$2" -IB -c 'import sysconfig; print(sysconfig.get_path("purelib"))' > "$overlay_site/reference.pth"
    SCIENCE_PYTHON=$overlay bash "$runner" science "$tmp/report.json" --help >"$tmp/overlay-help" 2>"$tmp/overlay-audit"
    cmp "$tmp/audit" "$tmp/overlay-audit"
    cmp "$tmp/help" "$tmp/overlay-help"
fi

# A .pth editable install selects exact CLI bytes in the candidate checkout.
git archive 7f490220a1b0afb495482d8ac4fd537898c063e7 components/cli/src | tar -xf - -C "$tmp/empty"
"$PYTHON" -I -B -m venv --without-pip "$tmp/venv"
export SCIENCE_PYTHON="$tmp/venv/bin/python"
site=$("$SCIENCE_PYTHON" -IB -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
echo "$tmp/empty/components/cli/src" > "$site/candidate.pth"
if bash "$tmp/empty/$runner" science "$tmp/report.json" --help >"$tmp/error" 2>&1; then exit 1; fi
grep -q 'Unexpected source import: winding_field' "$tmp/error"
cp -r "$tmp/empty/components/cli/src/winding_field" "$site/"
dist="$site/winding_field_cli-2.1.1.dist-info"
mkdir "$dist"
printf 'Name: winding-field-cli\nVersion: 2.1.1\n' > "$dist/METADATA"
echo '{"dir_info":{"editable":true}}' > "$dist/direct_url.json"
if bash "$tmp/empty/$runner" science "$tmp/report.json" --help >"$tmp/error" 2>&1; then exit 1; fi
grep -q 'Editable install: winding_field' "$tmp/error"
# A .pth entry pointing at loose sources with metadata is still not a venv.
mkdir "$tmp/loose"
rm "$dist/direct_url.json"
mv "$dist" "$site/winding_field" "$tmp/loose/"
echo "$tmp/loose" > "$site/candidate.pth"
if bash "$tmp/empty/$runner" science "$tmp/report.json" --help >"$tmp/error" 2>&1; then exit 1; fi
grep -q 'Unexpected wheel directory: winding_field' "$tmp/error"
[[ ! -e $tmp/report.json ]]
bash "$runner" unit 2>&1 | tee "$tmp/result"
grep -q '^Ran 23 tests in ' "$tmp/result"
grep -qx 'OK' "$tmp/result"
if compgen -G "$tmp/operation-history.*"; then exit 1; fi
