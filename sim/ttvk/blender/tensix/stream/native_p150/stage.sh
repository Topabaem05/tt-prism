#!/usr/bin/env bash
# Make a single transfer script for a demo or smoke run between full-frame strips.
set -eu
cd "$(dirname "$0")"
case "$1" in
  demo) script=demo_run; helper=native_demo ;;
  smoke) script=native_run; helper=native_smoke ;;
  *) exit 2 ;;
esac
echo 'set -eu'
for source in "$script.sh" "$helper.py" between.py; do
  echo "cat >$source <<'ENDSCRIPT'"
  cat "$source"
  echo ENDSCRIPT
done
echo "python3 -u between.py $2 $script.sh"
