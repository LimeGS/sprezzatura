set -eu
cd "$(dirname "$0")"
for k in CD h14AB h14CD;do
  until test -s ../log/extra-$k.exit;do sleep 12; done
  test -f ../run/pilot/b_0168_0009_0005/CD/b_0168_0009_0005/done.json
done
python sensitivity.py
