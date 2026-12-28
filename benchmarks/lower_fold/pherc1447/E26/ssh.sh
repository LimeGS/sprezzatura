#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
host=$1
[[ $host =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]
remote=/workspace/pherc1447-e26
connect() { ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ServerAliveInterval=20 "$host" "$@"; }
case "$2" in
 upload)
   connect "umask 077; mkdir '$remote'"
   scp -o BatchMode=yes -o StrictHostKeyChecking=yes e26.tar.gz e26.tar.gz.sha256 "$host:$remote/"
   connect "cd '$remote' && sha256sum -c e26.tar.gz.sha256 && tar -xzf e26.tar.gz"
   ;;
 pilot)
   connect "cd '$remote' && tmux new-session -d -s e26 'bash remote.sh pilot results >>pilot.log 2>&1'"
   ;;
 status)
   connect "cd '$remote'; tmux ls; tail -20 pilot.log; find results -name done.json | wc -l; nvidia-smi; df -h ."
   ;;
 copy)
   dest=$(mktemp -d ./checkpoint.XXXXXXXX)
   rsync -a --partial --exclude=cache --exclude='.partial-*' -e "ssh -o BatchMode=yes -o StrictHostKeyChecking=yes" "$host:$remote/results/" "$dest/"
   ;;
 *) echo 'Usage: bash ssh.sh HOST upload|pilot|status|copy';exit 2;;
esac
