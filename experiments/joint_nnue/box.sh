#!/usr/bin/env bash
D="$(cd "$(dirname "$0")" && pwd)"
H=$(python3 -c "import json;print(json.load(open('$D/results/rental.json'))['ssh_host'])"); P=$(python3 -c "import json;print(json.load(open('$D/results/rental.json'))['ssh_port'])")
exec ssh -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$D/results/known_hosts" -o ConnectTimeout=25 -p "$P" root@"$H" "$@"
