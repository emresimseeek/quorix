#!/bin/sh
# Lints and renders the chart for one node, three nodes and three nodes with security, and checks
# that invalid combinations are refused. Needs only Docker: helm runs from a pinned image.
#
#   sh deploy/helm/check.sh
set -eu
HELM_IMAGE="alpine/helm:4.3.3@sha256:7a67b35df96f2ebc295072d4748a82853224c8ea70eed5aaddc107482d0589ba"
here=$(cd "$(dirname "$0")" && pwd)
helm() { docker run --rm -v "$here/quorix:/chart:ro" "$HELM_IMAGE" "$@"; }

secure="--set security.enabled=true --set security.tlsSecretName=http-tls --set security.adminPasswordSecret.name=admin"
transport="--set security.transportTlsSecretName=transport-tls"

for case in \
  "one node|" \
  "three nodes|--set replicaCount=3" \
  "three nodes with security|--set replicaCount=3 $secure $transport"; do
  name=${case%%|*}; args=${case#*|}
  echo "== $name"
  # shellcheck disable=SC2086
  helm lint /chart $args
  # shellcheck disable=SC2086
  helm template quorix /chart --namespace quorix $args > /dev/null
done

echo "== a claim for snapshots"
# Without a claim the output must not change: a change would restart every pod.
if helm template quorix /chart --set replicaCount=3 | grep -qE 'path.repo|snapshots'; then
  echo "the default output names a snapshot directory" >&2; exit 1
fi
out=$(helm template quorix /chart --set replicaCount=3 --set snapshot.existingClaim=backup --set snapshot.subPath=quorix)
for want in 'path.repo:' 'claimName: backup' 'mountPath: "/var/lib/quorix/snapshots"' 'subPath: "quorix"'; do
  echo "$out" | grep -qF "$want" || { echo "output does not contain: $want" >&2; exit 1; }
done

echo "== the key for the credentials of connectors"
if helm template quorix /chart --set replicaCount=3 | grep -q 'QUORIX_ML_MASTER_KEY'; then
  echo "the default output names a key for connectors" >&2; exit 1
fi
helm template quorix /chart --set replicaCount=3 --set ml.masterKeySecret.name=ml-key | grep -A4 'QUORIX_ML_MASTER_KEY' \
  | grep -q 'name: ml-key' || { echo "the secret with the key is not used" >&2; exit 1; }

echo "== time for the recovery"
helm template quorix /chart | grep -A6 'startupProbe:' | grep -q 'failureThreshold: 720' || { echo "no startup probe" >&2; exit 1; }

refused() {
  want=$1; shift
  echo "== must be refused: $*"
  if out=$(helm template quorix /chart "$@" 2>&1); then echo "rendered, but should fail" >&2; exit 1; fi
  echo "$out" | grep -q "$want" || { echo "$out" >&2; echo "message does not contain: $want" >&2; exit 1; }
}
refused "replicaCount 2 is refused" --set replicaCount=2
refused "replicaCount is 0" --set replicaCount=0
refused "needs persistence.enabled=true" --set replicaCount=3 --set persistence.enabled=false
refused "requires security.transportTlsSecretName" --set replicaCount=3 $secure
refused "requires security.tlsSecretName" --set security.enabled=true
refused "use hard, soft or none" --set replicaCount=3 --set cluster.podAntiAffinity=maybe
refused "use an absolute path" --set snapshot.existingClaim=backup --set snapshot.mountPath=backup
refused "must not overlap the data" --set snapshot.existingClaim=backup --set snapshot.mountPath=/var/lib/quorix/data/snapshots
refused "must not overlap the data" --set snapshot.existingClaim=backup --set snapshot.mountPath=/var/lib/quorix
refused "use a relative path" --set snapshot.existingClaim=backup --set snapshot.subPath=../other
echo "ok"
