#!/usr/bin/env bash
# Stage optional color tests only after the demo has released the single card.
set -eu
cd "$(dirname "$0")"
echo 'set -eu'
echo 'cat >group-test.sh <<\ENDGROUP'
echo 'set -eu'
echo "base64 -d >overlay.tar.gz <<'ENDOVERLAY'"
base64 <"$1" |fold -w 76
echo
echo ENDOVERLAY
echo "echo '$(shasum -a256 "$1"|cut -c1-64)  overlay.tar.gz'|sha256sum -c -"
echo 'tar xzf overlay.tar.gz'
cat group_run.sh
echo ENDGROUP
echo 'cat >between-group.py <<\ENDPY'
cat between.py
echo ENDPY
cat <<'END'
for ((i=0;i<240;i++)); do
    if grep -q 'Frame controller resumed' out11;then break;fi
    sleep 10
done
grep -q 'Frame controller resumed' out11
END
echo "python3 -u between-group.py $2 group-test.sh"
