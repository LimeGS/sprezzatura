set -eu
cd "$(dirname "$0")"
for b in '100 5 4' '169 9 6' '169 9 5'; do
  file=../log/smooth-$(echo "$b"|tr ' ' '-').exit
  until test -f "$file"; do sleep 10; done
  test "$(cat "$file")" -eq 0
  python common.py $b
done
python stages.py smooth
for k in unlock unrefined;do
  until test -f ../log/$k.exit;do sleep 10; done
  test "$(cat ../log/$k.exit)" -eq 0
  python stages.py "$k"
done
python common.py 169 9 5 unrefined unlock
