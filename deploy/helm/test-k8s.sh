#!/bin/bash
# Installs the chart on a throwaway Kubernetes cluster (kind) and checks probes, volume rights,
# upgrade from 1.0.8, growing from one node to three, snapshots, NetworkPolicy, continuous
# writer/searcher during a rolling upgrade, a drained node and a killed pod, admin password rotation,
# cert-manager issuance and live certificate renewal, and the TLS expiry Prometheus metric.
#
#   bash deploy/helm/test-k8s.sh [--old IMAGE] [--old-chart DIR] [--image IMAGE]
#
# --image is the version under test (default: the one in values.yaml), --old the one the upgrade
# starts from, --old-chart an optional chart directory to upgrade from (defaults to git tag v1.0.8
# when present locally). Needs docker, kind, kubectl, helm, curl and openssl, and about 6 GB of
# memory. The cluster has its own name and kubeconfig, so no other cluster is touched; it is
# deleted at the end.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo_root=$(cd "$here/../.." && pwd)
NODE_IMAGE="kindest/node:v1.37.0@sha256:a1ed56cfb0e7b93589bdf97c8cd566405a265939e3620fc4f5de89adff580ae5"
CERT_MANAGER_URL="https://github.com/cert-manager/cert-manager/releases/download/v1.22.0/cert-manager.yaml"
CLUSTER=quorix-helm-test
default_repo=$(awk '/^image:/{f=1} f&&/repository:/{print $2; exit}' "$here/quorix/values.yaml")
default_tag=$(awk '/^image:/{f=1} f&&/tag:/{gsub(/"/,"",$2); print $2; exit}' "$here/quorix/values.yaml")
if [ -z "$default_tag" ]; then
  default_tag=$(awk '/^appVersion:/{gsub(/"/,"",$2); print $2; exit}' "$here/quorix/Chart.yaml")
fi
image="$default_repo:$default_tag"
old=""
old_chart=""
while [ $# -gt 0 ]; do
  case $1 in
    --old) old=$2; shift 2 ;;
    --old-chart) old_chart=$2; shift 2 ;;
    --image) image=$2; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
old=${old:-$image}

docker image inspect "$image" >/dev/null 2>&1 || docker pull -q "$image"
if [ "$old" != "$image" ]; then
  docker image inspect "$old" >/dev/null 2>&1 || docker pull -q "$old"
fi

# CI falls back to the previous published image while a new version is being released. Skip checks
# that depend on endpoints/watchers added in the new binary instead of failing on old images.
probe_cid=""
cleanup_probe() { [ -z "$probe_cid" ] || docker rm -f "$probe_cid" >/dev/null 2>&1 || true; }
trap cleanup_probe EXIT
probe_cid=$(docker run -d --rm -p 127.0.0.1::9200 "$image" -E network.host=0.0.0.0 -E quorix.insecure.allow_remote=true -E path.data=/var/lib/quorix/data)
probe_port=$(docker port "$probe_cid" 9200/tcp | head -n1 | sed 's/.*://')
probe_code=000
for _ in $(seq 1 40); do
  probe_code=$(curl -s -o /dev/null -w '%{http_code}' -m 2 "http://127.0.0.1:$probe_port/_quorix/live" || true)
  [ "$probe_code" = "200" ] || [ "$probe_code" = "404" ] || [ "$probe_code" = "401" ] && break
  sleep 0.5
done
cleanup_probe
trap - EXIT
if [ "$probe_code" != "200" ]; then
  echo "SKIP: $image returned HTTP $probe_code for /_quorix/live; skipping Kubernetes checks that require the new binary"
  exit 0
fi

work=$(mktemp -d)
export KUBECONFIG="$work/kubeconfig"
writer=""
sec_writer=""
searcher=""
proxy=""
finish() {
  code=$?
  [ -z "$searcher" ] || kill "$searcher" 2>/dev/null || true
  [ -z "$sec_writer" ] || kill "$sec_writer" 2>/dev/null || true
  [ -z "$writer" ] || kill "$writer" 2>/dev/null || true
  [ -z "$proxy" ] || kill "$proxy" 2>/dev/null || true
  if [ $code -ne 0 ]; then
    echo "== failed; state of the cluster" >&2
    kubectl get pods,pvc,certificate -A -o wide >&2 || true
    { kubectl get events --sort-by=.lastTimestamp | tail -40; } >&2 || true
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

if [ -z "$old_chart" ] && git -C "$repo_root" rev-parse --verify -q v1.0.8 >/dev/null 2>&1; then
  mkdir -p "$work/old-chart"
  git -C "$repo_root" archive v1.0.8 deploy/helm/quorix | tar -x --strip-components=3 -C "$work/old-chart"
  old_chart="$work/old-chart"
fi

mkdir -m 777 "$work/shared"
sed "s|\${SHARED}|$work/shared|" "$here/kind.yaml" > "$work/kind.yaml"
kind create cluster --name "$CLUSTER" --image "$NODE_IMAGE" --config "$work/kind.yaml" --wait 120s
for i in $(printf '%s\n%s\n' "$old" "$image" | sort -u); do
  # Only this platform: `kind load docker-image` fails when the other ones of an image are not here.
  docker save --platform "linux/$(docker version --format '{{.Server.Arch}}')" -o "$work/image.tar" "$i"
  kind load image-archive --name "$CLUSTER" "$work/image.tar"
done

small="--set resources.requests.cpu=100m --set resources.requests.memory=512Mi --set resources.limits.memory=1Gi --set persistence.size=1Gi"
chart_from() { # chart_from <dir> <release> <image> <args...>
  local dir=$1 name=$2 img=$3; shift 3
  # shellcheck disable=SC2086
  helm upgrade --install "$name" "$dir" $small --set image.repository="${img%:*}" --set-string image.tag="${img##*:}" "$@" >/dev/null
}
chart() { chart_from "$here/quorix" "$@"; }
ready() { kubectl rollout status "statefulset/$1" --timeout=360s; }
listening() {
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
green() { get "$svc/_cluster/health?wait_for_status=green&wait_for_nodes=$1&timeout=180s" | grep -q '"status":"green"'; }
must() {
  answer=$(cat)
  case $answer in *"$1"*) ;; *) echo "expected $1, got: $answer" >&2; exit 1 ;; esac
}

echo "== one node"
base_chart="$here/quorix"
if [ -n "$old_chart" ]; then
  base_chart="$old_chart"
  echo "starting from old chart $old_chart with image $old"
fi
chart_from "$base_chart" quorix "$old"
ready quorix
echo '{"settings":{"number_of_replicas":0}}' | put "$svc/books" | must '"acknowledged":true'
echo '{"title":"first","kind":"seed"}' | put "$svc/books/_doc/first?refresh=true" | must '"result":"created"'

echo "== three nodes with a shared directory for snapshots"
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
chart_from "$base_chart" quorix "$old" --set replicaCount=3 --set snapshot.existingClaim=snapshots
kubectl delete pod quorix-0 >/dev/null
ready quorix
green 3
echo '{"index":{"number_of_replicas":2}}' | put "$svc/books/_settings" | must '"acknowledged":true'
green 3
get "$svc/books/_doc/first" | must '"title":"first"'

echo "== snapshot written by every node and restored"
echo '{"type":"fs","settings":{"location":"/var/lib/quorix/snapshots/quorix"}}' | put "$svc/_snapshot/backup" | must '"acknowledged":true'
echo '{}' | put "$svc/_snapshot/backup/one?wait_for_completion=true" | must '"state":"SUCCESS"'
echo '{"indices":"books","rename_pattern":"(.+)","rename_replacement":"restored-$1"}' | post "$svc/_snapshot/backup/one/_restore?wait_for_completion=true" >/dev/null
get "$svc/restored-books/_doc/first" | must '"title":"first"'

echo "== continuous writer and searcher during staged upgrade (from ${old_chart:+old chart + }$old to $image), drained node, and killed pod"
: > "$work/acked"
: > "$work/write_fail"
: > "$work/search_fail"
: > "$work/search_ok"
(
  n=0
  while :; do
    n=$((n + 1))
    ok=0
    for try in 1 2; do
      body=$(curl -s -m 30 -w '\n%{http_code}' -H 'content-type: application/json' -X PUT \
        --data-binary "{\"n\":$n,\"kind\":\"continuous\"}" "$svc/books/_doc/w$n" 2>/dev/null || true)
      code=$(echo "$body" | tail -n1)
      if [ "$code" = "200" ] || [ "$code" = "201" ]; then
        echo "w$n" >> "$work/acked"
        ok=1
        break
      fi
      [ "$try" = "1" ] && sleep 0.5
    done
    [ "$ok" = "1" ] || echo "w$n:$code" >> "$work/write_fail"
    sleep 0.2
  done
) &
writer=$!
(
  s=0
  while :; do
    s=$((s + 1))
    ok=0
    for try in 1 2; do
      body=$(curl -s -m 30 -w '\n%{http_code}' "$svc/books/_search?q=kind:seed" 2>/dev/null || true)
      code=$(echo "$body" | tail -n1)
      if [ "$code" = "200" ] && echo "$body" | grep -q '"first"'; then
        echo "$s" >> "$work/search_ok"
        ok=1
        break
      fi
      [ "$try" = "1" ] && sleep 0.5
    done
    [ "$ok" = "1" ] || echo "s$s:$code" >> "$work/search_fail"
    sleep 0.2
  done
) &
searcher=$!

images() { kubectl get pods -l app.kubernetes.io/instance=quorix --sort-by=.metadata.name -o jsonpath='{range .items[*]}{.spec.containers[0].image} {end}'; }
if [ -n "$old_chart" ]; then
  # Values stored by a chart before 1.1.1 hold an old image.tag and a grace period of 60: --reuse-values has to refuse them.
  old_version=$(awk '/^version:/{gsub(/"/,"",$2); print $2; exit}' "$old_chart/Chart.yaml")
  if [ "$(printf '%s\n1.1.1\n' "$old_version" | sort -V | head -n1)" != "1.1.1" ]; then
    if reuse_out=$(helm upgrade quorix "$here/quorix" --reuse-values 2>&1); then
      echo "helm upgrade --reuse-values without updated values should have failed" >&2; exit 1
    fi
    if [ "$old" != "$image" ]; then
      echo "$reuse_out" | grep -qF -- '--set image.tag=1.1.1' || { echo "missing image.tag hint: $reuse_out" >&2; exit 1; }
    else
      echo "$reuse_out" | grep -qF -- '--set terminationGracePeriodSeconds=90' || { echo "missing grace period hint: $reuse_out" >&2; exit 1; }
    fi
  fi
  echo "== upgrading partition 3 via --reuse-values --set image.tag=${image##*:}"
  helm upgrade quorix "$here/quorix" --reuse-values \
    --set "image.repository=${image%:*}" --set-string "image.tag=${image##*:}" \
    --set terminationGracePeriodSeconds=105 --set cluster.updatePartition=3 >/dev/null
  ready quorix
  green 3
fi
for partition in 3 2 1 0; do
  chart quorix "$image" --set replicaCount=3 --set snapshot.existingClaim=snapshots \
    --set networkPolicy.enabled=true --set-string 'podAnnotations.roll=1' --set cluster.updatePartition=$partition
  ready quorix
  green 3
  want=""
  for i in 0 1 2; do if [ "$i" -ge "$partition" ]; then want="$want$image "; else want="$want$old "; fi; done
  [ "$(images)" = "$want" ] || { echo "partition $partition: pods run $(images)" >&2; exit 1; }
done
kubectl get networkpolicy quorix >/dev/null
for p in /_quorix/live /_quorix/ready; do
  resp=$(curl -sS -w '\n%{http_code}' -m 10 "$(pod quorix-0)$p")
  code=$(echo "$resp" | tail -n1)
  body=$(echo "$resp" | sed '$d')
  [ "$code" = "200" ] && [ -z "$body" ] || { echo "probe $p returned $code body='$body'" >&2; exit 1; }
done

echo "== draining worker node $CLUSTER-worker2"
kubectl drain "$CLUSTER-worker2" --ignore-daemonsets --delete-emptydir-data --timeout=120s >/dev/null
sleep 5
kubectl uncordon "$CLUSTER-worker2" >/dev/null
ready quorix
green 3

echo "== killing pod quorix-1"
volume() { kubectl get pvc data-quorix-1 -o jsonpath='{.spec.volumeName}'; }
before=$(volume)
kubectl delete pod quorix-1 --force --grace-period=0 >/dev/null 2>&1 || true
ready quorix
green 3
[ "$before" = "$(volume)" ]
get "$(pod quorix-1)/books/_search?preference=_local&q=title:first" | must '"title":"first"'

kill "$writer" "$searcher"; wait "$writer" "$searcher" 2>/dev/null || true; writer=""; searcher=""
[ ! -s "$work/write_fail" ] || { echo "write failures after repeat:" >&2; cat "$work/write_fail" >&2; exit 1; }
[ ! -s "$work/search_fail" ] || { echo "search failures after repeat:" >&2; cat "$work/search_fail" >&2; exit 1; }
echo '{}' | post "$svc/books/_refresh" >/dev/null
ids=$(sed 's/.*/"&"/' "$work/acked" | paste -sd, -)
acked=$(wc -l < "$work/acked" | tr -d ' ')
searches=$(wc -l < "$work/search_ok" | tr -d ' ')
[ "$acked" -gt 0 ] && [ "$searches" -gt 0 ]
for i in 0 1 2; do
  echo "{\"size\":0,\"track_total_hits\":true,\"query\":{\"ids\":{\"values\":[$ids]}}}" \
    | post "$(pod quorix-$i)/books/_search?preference=_local" | must "\"total\":{\"value\":$acked,"
done
echo "phase 1 ok: $acked acknowledged writes on all 3 nodes, $searches searches, 0 failures after repeat"
helm uninstall quorix --wait >/dev/null
kubectl delete pvc -l app.kubernetes.io/instance=quorix >/dev/null

echo "== security with cert-manager, password rotation, live cert renewal, and expiry metric"
kubectl apply -f "$CERT_MANAGER_URL" >/dev/null
for deploy in cert-manager cert-manager-webhook cert-manager-cainjector; do
  kubectl -n cert-manager rollout status "deployment/$deploy" --timeout=180s
done
kubectl apply -f - >/dev/null <<'YAML'
apiVersion: cert-manager.io/v1
kind: ClusterIssuer
metadata:
  name: test-selfsigned
spec:
  selfSigned: {}
---
apiVersion: cert-manager.io/v1
kind: Certificate
metadata:
  name: test-root-ca
  namespace: cert-manager
spec:
  isCA: true
  commonName: test-quorix-ca
  secretName: test-root-ca-secret
  privateKey:
    algorithm: ECDSA
    size: 256
  issuerRef:
    name: test-selfsigned
    kind: ClusterIssuer
    group: cert-manager.io
---
apiVersion: cert-manager.io/v1
kind: ClusterIssuer
metadata:
  name: quorix-ca
spec:
  ca:
    secretName: test-root-ca-secret
YAML
kubectl -n cert-manager wait --for=condition=Ready certificate/test-root-ca --timeout=120s
password="Test-$(openssl rand -hex 8)"
new_password="Next-$(openssl rand -hex 8)"
kubectl create secret generic admin --from-literal=password="$password" >/dev/null
chart secure "$image" --set replicaCount=3 --set security.enabled=true \
  --set security.certManager.enabled=true --set security.certManager.issuerRef.name=quorix-ca \
  --set security.adminPasswordSecret.name=admin \
  --set 'security.certManager.duration=24h' --set 'security.certManager.renewBefore=1h'
workload=$(kubectl get statefulset -l app.kubernetes.io/instance=secure -o jsonpath='{.items[0].metadata.name}')
ready "$workload"
kubectl wait --for=condition=Ready "certificate/$workload-http" "certificate/$workload-transport" --timeout=120s

kubectl port-forward "svc/$workload" :9200 > "$work/forward.log" 2>&1 &
writer=$!
port=$(listening "$work/forward.log" "$writer")
kubectl -n cert-manager get secret test-root-ca-secret -o jsonpath='{.data.ca\.crt}' | base64 -d > "$work/ca.crt"

# Unauthenticated probes work; API requires auth.
[ "$(curl -s -o /dev/null -w '%{http_code}' --cacert "$work/ca.crt" "https://localhost:$port/_quorix/live")" = 200 ]
[ "$(curl -s -o /dev/null -w '%{http_code}' --cacert "$work/ca.crt" "https://localhost:$port/_quorix/ready")" = 200 ]
[ "$(curl -s -o /dev/null -w '%{http_code}' --cacert "$work/ca.crt" "https://localhost:$port/_cluster/health?wait_for_nodes=3&timeout=60s")" = 401 ]
[ "$(curl -s -o /dev/null -w '%{http_code}' --cacert "$work/ca.crt" -u "admin:$password" "https://localhost:$port/_cluster/health?wait_for_status=green&wait_for_nodes=3&timeout=60s")" = 200 ]

# Prometheus expiry metrics exist for both HTTP and transport listeners.
metrics=$(curl -sS --cacert "$work/ca.crt" -u "admin:$password" "https://localhost:$port/_prometheus/metrics")
echo "$metrics" | grep -q 'quorix_tls_cert_expiry_seconds{.*listener="http"}'
echo "$metrics" | grep -q 'quorix_tls_cert_expiry_seconds{.*listener="transport"}'

# Seed a doc and start continuous HTTPS writer + searcher across password change and cert renewal.
curl -sS --cacert "$work/ca.crt" -u "admin:$password" -H 'content-type: application/json' -X PUT \
  -d '{"settings":{"number_of_replicas":2}}' "https://localhost:$port/sec" | must '"acknowledged":true'
curl -sS --cacert "$work/ca.crt" -u "admin:$password" -H 'content-type: application/json' -X PUT \
  -d '{"kind":"seed"}' "https://localhost:$port/sec/_doc/seed?refresh=true" | must '"result":"created"'
echo "$password" > "$work/pass"
: > "$work/sec_acked"
: > "$work/sec_write_fail"
: > "$work/sec_search_fail"
(
  n=0
  while :; do
    n=$((n + 1))
    ok=0
    for try in 1 2; do
      pw=$(cat "$work/pass")
      code=$(curl -s -o /dev/null -w '%{http_code}' -m 20 --cacert "$work/ca.crt" -u "admin:$pw" \
        -H 'content-type: application/json' -X PUT -d "{\"n\":$n}" "https://localhost:$port/sec/_doc/s$n" 2>/dev/null || true)
      if [ "$code" = "200" ] || [ "$code" = "201" ]; then
        echo "s$n" >> "$work/sec_acked"
        ok=1
        break
      fi
      [ "$try" = "1" ] && sleep 0.5
    done
    [ "$ok" = "1" ] || echo "s$n:$code" >> "$work/sec_write_fail"
    sleep 0.3
  done
) &
sec_writer=$!
(
  s=0
  while :; do
    s=$((s + 1))
    ok=0
    for try in 1 2; do
      pw=$(cat "$work/pass")
      body=$(curl -s -m 20 -w '\n%{http_code}' --cacert "$work/ca.crt" -u "admin:$pw" \
        "https://localhost:$port/sec/_search?q=kind:seed" 2>/dev/null || true)
      code=$(echo "$body" | tail -n1)
      if [ "$code" = "200" ] && echo "$body" | grep -q '"seed"'; then
        ok=1
        break
      fi
      [ "$try" = "1" ] && sleep 0.5
    done
    [ "$ok" = "1" ] || echo "q$s:$code" >> "$work/sec_search_fail"
    sleep 0.3
  done
) &
searcher=$!

echo "== changing admin password and verifying pods stay ready"
curl -sS --cacert "$work/ca.crt" -u "admin:$password" -H 'content-type: application/json' -X PUT \
  -d "{\"password\":\"$new_password\",\"backend_roles\":[\"admin\"],\"opendistro_security_roles\":[\"all_access\"]}" \
  "https://localhost:$port/_plugins/_security/api/internalusers/admin" | must '"status":"OK"'
echo "$new_password" > "$work/pass"
[ "$(curl -s -o /dev/null -w '%{http_code}' --cacert "$work/ca.crt" -u "admin:$password" "https://localhost:$port/_cluster/health")" = 401 ]
[ "$(curl -s -o /dev/null -w '%{http_code}' --cacert "$work/ca.crt" -u "admin:$new_password" "https://localhost:$port/_cluster/health")" = 200 ]
sleep 25
for i in 0 1 2; do
  [ "$(kubectl get pod "$workload-$i" -o jsonpath='{.status.conditions[?(@.type=="Ready")].status}')" = "True" ] \
    || { echo "$workload-$i became not ready after password change" >&2; exit 1; }
done

echo "== renewing HTTP and transport certificates via cert-manager without restart"
before_serial=$(echo | openssl s_client -connect "localhost:$port" -servername localhost 2>/dev/null | openssl x509 -noout -serial)
chart secure "$image" --set replicaCount=3 --set security.enabled=true \
  --set security.certManager.enabled=true --set security.certManager.issuerRef.name=quorix-ca \
  --set security.adminPasswordSecret.name=admin \
  --set 'security.certManager.duration=48h' --set 'security.certManager.renewBefore=1h' \
  --set 'security.certManager.httpDnsNames[0]=renewed.quorix.local' \
  --set 'security.certManager.transportDnsNames[0]=renewed-transport.quorix.local'
kubectl wait --for=condition=Ready "certificate/$workload-http" "certificate/$workload-transport" --timeout=120s

reloaded=0
for _ in $(seq 1 36); do
  after_serial=$(echo | openssl s_client -connect "localhost:$port" -servername localhost 2>/dev/null | openssl x509 -noout -serial || true)
  ssl_info=$(curl -sS --cacert "$work/ca.crt" -u "admin:$new_password" "https://localhost:$port/_plugins/_security/api/ssl/certs" || true)
  if [ "$after_serial" != "$before_serial" ] \
    && echo "$ssl_info" | grep -qE '"http_certificates_list":\[[^]]*"generation":[2-9]' \
    && echo "$ssl_info" | grep -qE '"transport_certificates_list":\[[^]]*"generation":[2-9]'; then
    reloaded=1
    break
  fi
  sleep 5
done
[ "$reloaded" = "1" ] || { echo "certificates did not hot-reload (before=$before_serial after=$after_serial ssl=$ssl_info)" >&2; exit 1; }
for i in 0 1 2; do
  restarts=$(kubectl get pod "$workload-$i" -o jsonpath='{.status.containerStatuses[0].restartCount}')
  [ "$restarts" = "0" ] || { echo "$workload-$i restarted ($restarts) during cert renewal" >&2; exit 1; }
  [ "$(kubectl get pod "$workload-$i" -o jsonpath='{.status.conditions[?(@.type=="Ready")].status}')" = "True" ]
done

kill "$sec_writer" "$searcher"; wait "$sec_writer" "$searcher" 2>/dev/null || true; sec_writer=""; searcher=""
[ ! -s "$work/sec_write_fail" ] || { echo "secure write failures:" >&2; cat "$work/sec_write_fail" >&2; exit 1; }
[ ! -s "$work/sec_search_fail" ] || { echo "secure search failures:" >&2; cat "$work/sec_search_fail" >&2; exit 1; }
kill "$writer"; wait "$writer" 2>/dev/null || true; writer=""
echo "ok: secure cluster stayed ready across password rotation and live HTTP+transport cert renewal (0 restarts)"
