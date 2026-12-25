#!/bin/bash
# Installs the chart on a throwaway Kubernetes cluster (kind) and checks what check.sh cannot: probes, volume
# rights, growing from one node to three, a deleted pod, a staged upgrade, snapshots and security.
#
#   bash deploy/helm/test-k8s.sh [--old IMAGE] [--image IMAGE]
#
# --image is the version under test (default: the one in values.yaml), --old the one the upgrade starts from.
# Images are taken from the local Docker, or pulled. Needs docker, kind, kubectl, helm, curl and openssl, and about 6 GB of
# memory. The cluster has its own name and kubeconfig, so no other cluster is touched; it is deleted at the end.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
NODE_IMAGE="kindest/node:v1.37.0@sha256:a1ed56cfb0e7b93589bdf97c8cd566405a265939e3620fc4f5de89adff580ae5"
CLUSTER=quorix-helm-test
image="$(awk '/^image:/{f=1} f&&/repository:/{r=$2} f&&/tag:/{gsub(/"/,"",$2); print r":"$2; exit}' "$here/quorix/values.yaml")"
old=""
while [ $# -gt 0 ]; do
  case $1 in
    --old) old=$2; shift 2 ;;
    --image) image=$2; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
old=${old:-$image}

work=$(mktemp -d)
export KUBECONFIG="$work/kubeconfig"
writer=""
proxy=""
finish() {
  code=$?
  [ -z "$proxy" ] || kill "$proxy" 2>/dev/null || true
  [ -z "$writer" ] || kill "$writer" 2>/dev/null || true
  if [ $code -ne 0 ]; then
    echo "== failed; state of the cluster" >&2
    kubectl get pods,pvc -o wide >&2 || true
    { kubectl get events --sort-by=.lastTimestamp | tail -30; } >&2 || true
    for pod in $(kubectl get pods -o name 2>/dev/null); do echo "-- $pod" >&2; kubectl logs --tail=30 "$pod" >&2 || true; done
  fi
  # The snapshots belong to the user of the container, so only the cluster can delete them.
  docker exec "$CLUSTER-worker" find /shared -mindepth 1 -delete >/dev/null 2>&1 || true
  kind delete cluster --name "$CLUSTER" >/dev/null 2>&1 || true
  rm -rf "$work" || true
  exit $code
}
trap finish EXIT

if kind get clusters 2>/dev/null | grep -qx "$CLUSTER"; then
  echo "a cluster named $CLUSTER exists already; delete it first" >&2; trap - EXIT; exit 1
fi
mkdir -m 777 "$work/shared"
sed "s|\${SHARED}|$work/shared|" "$here/kind.yaml" > "$work/kind.yaml"
kind create cluster --name "$CLUSTER" --image "$NODE_IMAGE" --config "$work/kind.yaml" --wait 120s
for i in $(printf '%s\n%s\n' "$old" "$image" | sort -u); do
  docker image inspect "$i" >/dev/null 2>&1 || docker pull -q "$i"
  # Only this platform: `kind load docker-image` fails when the other ones of an image are not here.
  docker save --platform "linux/$(docker version --format '{{.Server.Arch}}')" -o "$work/image.tar" "$i"
  kind load image-archive --name "$CLUSTER" "$work/image.tar"
done

small="--set resources.requests.cpu=100m --set resources.requests.memory=512Mi --set resources.limits.memory=1Gi --set persistence.size=1Gi"
chart() { # chart <release> <image> <args...>
  local name=$1 img=$2; shift 2
  # shellcheck disable=SC2086
  helm upgrade --install "$name" "$here/quorix" $small --set image.repository="${img%:*}" --set-string image.tag="${img##*:}" "$@" >/dev/null
}
ready() { kubectl rollout status "statefulset/$1" --timeout=300s; }
# Requests go through the API server, so they survive the restart of a pod. Prints the port of 127.0.0.1.
listening() { # listening <log> <process that writes it>
  while kill -0 "$2" 2>/dev/null; do
    port=$(sed -nE 's/^(Starting to serve on|Forwarding from) 127.0.0.1:([0-9]+).*/\2/p' "$1")
    [ -z "$port" ] || { echo "$port"; return; }
    sleep 0.1
  done
  cat "$1" >&2; return 1
}
kubectl proxy --port=0 > "$work/proxy.log" 2>&1 &
proxy=$!
api="http://127.0.0.1:$(listening "$work/proxy.log" "$proxy")/api/v1/namespaces/default"
pod() { echo "$api/pods/$1:9200/proxy"; }
svc=$api/services/quorix:9200/proxy
get() { curl -sS -m 150 "$1"; }
post() { curl -sS -m 150 -H 'content-type: application/json' -X POST --data-binary @- "$1"; }
put() { curl -sS -m 150 -H 'content-type: application/json' -X PUT --data-binary @- "$1"; }
green() { get "$svc/_cluster/health?wait_for_status=green&wait_for_nodes=$1&timeout=120s" | grep -q '"status":"green"'; }
must() { # reads an answer that has to contain the text
  answer=$(cat)
  case $answer in *"$1"*) ;; *) echo "expected $1, got: $answer" >&2; exit 1 ;; esac
}

echo "== one node"
chart quorix "$old"
ready quorix
echo '{"settings":{"number_of_replicas":0}}' | put "$svc/books" | must '"acknowledged":true'
echo '{"title":"first"}' | post "$svc/books/_doc/first?refresh=true" | must '"result":"created"'

echo "== three nodes, with a shared directory for snapshots"
kubectl apply -f - >/dev/null <<'YAML'
apiVersion: v1
kind: PersistentVolume
metadata: { name: snapshots }
spec:
  capacity: { storage: 1Gi }
  accessModes: [ReadWriteMany]
  storageClassName: ""
  claimRef: { namespace: default, name: snapshots }
  hostPath: { path: /shared }
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata: { name: snapshots }
spec:
  accessModes: [ReadWriteMany]
  storageClassName: ""
  resources: { requests: { storage: 1Gi } }
YAML
chart quorix "$old" --set replicaCount=3 --set snapshot.existingClaim=snapshots
kubectl delete pod quorix-0 >/dev/null # the new pods wait for it, see deploy/README.md
ready quorix
green 3
echo '{"index":{"number_of_replicas":2}}' | put "$svc/books/_settings" | must '"acknowledged":true'
green 3
get "$svc/books/_doc/first" | must '"title":"first"'

echo "== a snapshot is written by every node and restored"
echo '{"type":"fs","settings":{"location":"/var/lib/quorix/snapshots/quorix"}}' | put "$svc/_snapshot/backup" | must '"acknowledged":true'
echo '{}' | put "$svc/_snapshot/backup/one?wait_for_completion=true" | must '"state":"SUCCESS"'
echo '{"indices":"books","rename_pattern":"(.+)","rename_replacement":"restored-$1"}' | post "$svc/_snapshot/backup/one/_restore?wait_for_completion=true" >/dev/null
get "$svc/restored-books/_doc/first" | must '"title":"first"'

echo "== a deleted pod comes back with its data"
volume() { kubectl get pvc data-quorix-1 -o jsonpath='{.spec.volumeName}'; }
before=$(volume)
kubectl delete pod quorix-1 --wait=true >/dev/null
ready quorix
green 3
[ "$before" = "$(volume)" ]
get "$(pod quorix-1)/books/_search?preference=_local&q=title:first" | must '"title":"first"'

echo "== staged upgrade from $old to $image"
: > "$work/acked"
(
  n=0
  while :; do
    n=$((n + 1))
    if echo "{\"n\":$n}" | post "$svc/books/_doc/w$n" 2>/dev/null | grep -q '"result":"created"'; then echo "w$n" >> "$work/acked"; fi
  done
) &
writer=$!
images() { kubectl get pods -l app.kubernetes.io/instance=quorix --sort-by=.metadata.name -o jsonpath='{range .items[*]}{.spec.containers[0].image} {end}'; }
for partition in 3 2 1 0; do
  chart quorix "$image" --set replicaCount=3 --set snapshot.existingClaim=snapshots --set cluster.updatePartition=$partition
  ready quorix
  green 3
  want=""
  for i in 0 1 2; do if [ "$i" -ge "$partition" ]; then want="$want$image "; else want="$want$old "; fi; done
  [ "$(images)" = "$want" ] || { echo "partition $partition: pods run $(images)" >&2; exit 1; }
done
kill "$writer"; wait "$writer" 2>/dev/null || true; writer=""
echo '{}' | post "$svc/books/_refresh" >/dev/null
ids=$(sed 's/.*/"&"/' "$work/acked" | paste -sd, -)
acked=$(wc -l < "$work/acked" | tr -d ' ')
[ "$acked" -gt 0 ]
for i in 0 1 2; do
  echo "{\"size\":0,\"track_total_hits\":true,\"query\":{\"ids\":{\"values\":[$ids]}}}" \
    | post "$(pod quorix-$i)/books/_search?preference=_local" | must "\"total\":{\"value\":$acked,"
done
echo "$acked acknowledged writes, all of them on every node"
helm uninstall quorix --wait >/dev/null
kubectl delete pvc -l app.kubernetes.io/instance=quorix >/dev/null

echo "== security with TLS"
cd "$work"
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -keyout ca.key -out ca.crt -days 2 \
  -subj "/CN=test-ca" -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign,cRLSign" 2>/dev/null
openssl req -new -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -keyout tls.key -out tls.csr -subj "/CN=quorix" 2>/dev/null
printf 'subjectAltName=DNS:quorix-transport,DNS:localhost,IP:127.0.0.1\nextendedKeyUsage=serverAuth,clientAuth\nkeyUsage=digitalSignature\n' > ext.cnf
openssl x509 -req -in tls.csr -CA ca.crt -CAkey ca.key -CAcreateserial -out tls.crt -days 2 -extfile ext.cnf 2>/dev/null
password="Test-$(openssl rand -hex 8)"
kubectl create secret tls http-tls --cert=tls.crt --key=tls.key >/dev/null
kubectl create secret generic transport-tls --from-file=tls.crt --from-file=tls.key --from-file=ca.crt >/dev/null
kubectl create secret generic admin --from-literal=password="$password" >/dev/null
chart secure "$image" --set replicaCount=3 --set security.enabled=true --set security.tlsSecretName=http-tls \
  --set security.transportTlsSecretName=transport-tls --set security.adminPasswordSecret.name=admin
workload=$(kubectl get statefulset -l app.kubernetes.io/instance=secure -o jsonpath='{.items[0].metadata.name}')
ready "$workload"
kubectl port-forward "pod/$workload-0" :9200 > forward.log 2>&1 &
writer=$!
port=$(listening forward.log "$writer")
status() { curl -s -o /dev/null -w '%{http_code}' --cacert ca.crt "$@" "https://localhost:$port/_cluster/health?wait_for_nodes=3&timeout=60s"; }
[ "$(status)" = 401 ]
[ "$(status -u "admin:$password")" = 200 ]
echo "ok"
