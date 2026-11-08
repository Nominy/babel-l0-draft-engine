#!/usr/bin/env bash
# Switch babel-cdenoise-r2-coordinator between two staged L0 swarm releases (run as root on ethernetservers).
# Repository copy: drafting/l0-draft-engine/deploy/l0-switch-release.sh; install with
#   scp deploy/l0-switch-release.sh ethernetservers:/root/l0-switch-release.sh
# FROM and TO name a release directory under /opt/babel/releases and its control file in <release>/controls:
#   FROM=l0-swarm-20261102-r2:service-0402-r2.json TO=l0-swarm-20261108-r5:service-1108-r5.json l0-switch-release.sh cutover
#   l0-switch-release.sh cutover    FROM -> TO (backs the live drop-in up first); smoke; on failure back to FROM
#   l0-switch-release.sh rollback   TO -> FROM (restores that backup); smoke
#   l0-switch-release.sh smoke      only the smoke of the live coordinator (changes nothing; FROM/TO not needed)
# DRY_RUN=1: every check, the exact drop-in that would be installed and a smoke of the live coordinator; no service change.
# FORCE=1: skip the idle gate (only when the coordinator is already down/unhealthy).
# SMOKE_WAIT (default 240 s): how long the smoke waits for /health and for volunteers to re-register.
# SMOKE_RELEASE: the release the smoke requires ready; default the served release with an LLM text decoder (LFM3).
# Idle gate: the stop does not drain in-flight swarm jobs (donors lose the listener), so it runs only at jobs 0, queued 0.
# Smoke: /health answers 200 with swarm counters, and /v1/e2e/capabilities lists the LFM3 release ready for both
# timing (e2e-transcribe) and drafting (e2e-draft). A failed cutover smoke reinstalls the FROM drop-in, restarts,
# smokes it, renames the backup to $BAK.rolled-back-<time> (so a later cutover can run again) and exits 1.
# Log: /root/l0-switch-release.log (append, timestamped).
set -euo pipefail
exec > >(while IFS= read -r line; do printf '%s %s\n' "$(date -u +%FT%TZ)" "$line"; done | tee -a /root/l0-switch-release.log) 2>&1
MODE=${1:?cutover|rollback|smoke}
U=babel-cdenoise-r2-coordinator.service
D=/etc/systemd/system/babel-cdenoise-r2-coordinator.service.d
LIVE=$D/zz-l0-replacement.conf
RELEASES=/opt/babel/releases
VENV=/opt/babel/releases/release-c-denoise-v3-2026-10-03-ready/coordinator-venv/bin/python
COORDINATOR=http://127.0.0.1:18770
dropin() {  # $1 release dir, $2 control file name
  printf '[Service]\nWorkingDirectory=%s/backend\nExecStart=\nExecStart=%s %s/remote-service.py supervise %s/controls/%s\nKillMode=mixed\nTimeoutStopSec=960\n' \
    "$1" "$VENV" "$1" "$1" "$2"
}
control_dir() {  # $1 release dir, $2 control file name: the supervisor's control directory (exit receipt)
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["control"])' "$1/controls/$2"
}
smoke() {  # 0 when the live coordinator serves the LFM3 release ready for timing and drafting within SMOKE_WAIT
  local deadline=$(( $(date +%s) + ${SMOKE_WAIT:-240} )) health capabilities verdict
  while :; do
    health=$(curl -sS -m 10 -w '\n%{http_code}' $COORDINATOR/health 2>&1 || true)
    capabilities=$(curl -sS -m 10 -w '\n%{http_code}' $COORDINATOR/v1/e2e/capabilities 2>&1 || true)
    if verdict=$(python3 - "$health" "$capabilities" "${SMOKE_RELEASE:-}" <<'PY'
import json, sys
def answer(raw):
    body, _, code = raw.rpartition("\n")
    try:
        return code, json.loads(body)
    except ValueError:
        return code, None
def fail(message):
    print(message.replace("\n", " "))
    sys.exit(1)
code, health = answer(sys.argv[1])
if code != "200" or not isinstance(health, dict) or not isinstance(health.get("swarm"), dict):
    fail(f"health: HTTP {code} {sys.argv[1][:160]!r}")
swarm = health["swarm"]
code, caps = answer(sys.argv[2])
releases = caps.get("releases") if isinstance(caps, dict) else None
if code != "200" or not isinstance(releases, dict):
    fail(f"capabilities: HTTP {code} {sys.argv[2][:160]!r}")
llm = sorted(r for r, ops in releases.items() if isinstance(ops, dict) and (ops.get("e2e-draft") or {}).get("textDecoder"))
release = sys.argv[3] or (llm[-1] if llm else "")
ops = releases.get(release) or {}
timing = (ops.get("e2e-transcribe") or {}).get("ready") is True
drafting = (ops.get("e2e-draft") or {}).get("ready") is True
state = f"release={release or 'none'} timing={'ready' if timing else 'NOT ready'} drafting={'ready' if drafting else 'NOT ready'} health.ok={health.get('ok')} workers={swarm.get('workers')} jobs={swarm.get('jobs')} queued={swarm.get('queued')}"
print(state)
sys.exit(0 if timing and drafting else 1)
PY
    ); then
      echo "smoke PASS: $verdict"
      return 0
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
      echo "smoke FAIL after ${SMOKE_WAIT:-240}s: $verdict"
      return 1
    fi
    echo "smoke waiting: $verdict"
    sleep 10
  done
}
switch_to() {  # $1 drop-in to install, $2 control dir of the release being stopped
  printf '%s\n' "$1" > $LIVE.new && mv $LIVE.new $LIVE
  systemctl daemon-reload
  t0=$(date +%s); systemctl stop $U; echo "stopped in $(( $(date +%s) - t0 ))s; exit receipt: $(cat $2/exit.json 2>/dev/null || echo none)"
  systemctl start $U
  sleep 3; systemctl is-active $U; systemctl show $U -p ExecMainPID -p ExecMainStartTimestamp -p DropInPaths
}
if [ "$MODE" = smoke ]; then
  if smoke; then exit 0; else exit 1; fi
fi
FROM_DIR=$RELEASES/${FROM:?FROM=<release dir>:<control file>}; FROM_DIR=${FROM_DIR%%:*}; FROM_CONTROL=${FROM##*:}
TO_DIR=$RELEASES/${TO:?TO=<release dir>:<control file>}; TO_DIR=${TO_DIR%%:*}; TO_CONTROL=${TO##*:}
BAK=/root/zz-l0-replacement.conf.bak-$(basename "$FROM_DIR")
test -f "$FROM_DIR/controls/$FROM_CONTROL"; test -f "$TO_DIR/controls/$TO_CONTROL"
case $MODE in
  cutover)  FROM_CTL=$(control_dir "$FROM_DIR" "$FROM_CONTROL"); TARGET=$(dropin "$TO_DIR" "$TO_CONTROL")
            grep -qF "$FROM_DIR/controls/$FROM_CONTROL" $LIVE || { echo "ABORT: live drop-in is not $FROM"; exit 1; } ;;
  rollback) FROM_CTL=$(control_dir "$TO_DIR" "$TO_CONTROL"); TARGET=$(cat $BAK)
            grep -qF "$FROM_DIR/controls/$FROM_CONTROL" $BAK || { echo "ABORT: backup is not the $FROM drop-in"; exit 1; } ;;
  *) echo "usage: FROM=<release>:<control> TO=<release>:<control> $0 cutover|rollback; $0 smoke"; exit 2 ;;
esac
echo "mode=$MODE from=$FROM to=$TO dry_run=${DRY_RUN:-0} live drop-in sha256=$(sha256sum $LIVE | cut -c1-16)"
H=$(curl -sS -m 20 $COORDINATOR/health || true)
if [ "${FORCE:-0}" != 1 ]; then
  python3 -c 'import json,sys; s=json.loads(sys.argv[1])["swarm"]; print("idle gate:", s); sys.exit(0 if s["jobs"] == 0 and s["queued"] == 0 else 1)' "$H" \
    || { echo "ABORT: swarm busy or health unreadable; nothing changed, retry later (FORCE=1 only if the coordinator is down)"; exit 1; }
fi
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "DRY RUN: would install drop-in:"; printf '%s\n' "$TARGET"
  echo "DRY RUN: diff live -> target:"; diff <(cat $LIVE) <(printf '%s\n' "$TARGET") || true
  echo "DRY RUN: smoke of the live coordinator (the switch would require the same after restart):"
  SMOKE_WAIT=0 smoke || true
  exit 0
fi
if [ "$MODE" = cutover ]; then
  [ -e $BAK ] && { echo "ABORT: $BAK exists; refusing to overwrite a backup"; exit 1; }
  cp -a $LIVE $BAK; echo "backup: $BAK sha256=$(sha256sum $BAK | cut -c1-16)"
fi
switch_to "$TARGET" "$FROM_CTL"
if smoke; then
  echo "done: $MODE"
  exit 0
fi
if [ "$MODE" = cutover ]; then
  echo "CUTOVER SMOKE FAILED: rolling back to $FROM"
  switch_to "$(cat $BAK)" "$(control_dir "$TO_DIR" "$TO_CONTROL")"
  if smoke; then echo "rollback to $FROM is serving"; else echo "ROLLBACK SMOKE FAILED TOO: the coordinator needs attention"; fi
  mv $BAK $BAK.rolled-back-$(date -u +%Y%m%dT%H%M%SZ)
  echo "backup moved aside; a later cutover can run again"
else
  echo "ROLLBACK SMOKE FAILED: the coordinator needs attention"
fi
exit 1
