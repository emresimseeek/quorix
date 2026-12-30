#!/bin/sh
# Lints and renders the chart for one node, three nodes, three nodes with security, and production
# options, and checks that invalid combinations are refused. Uses `helm` from PATH if available, or
# the pinned Docker image otherwise.
#
#   sh deploy/helm/check.sh
set -eu
HELM_IMAGE="alpine/helm:4.3.3@sha256:7a67b35df96f2ebc295072d4748a82853224c8ea70eed5aaddc107482d0589ba"
here=$(cd "$(dirname "$0")" && pwd)
if command -v helm >/dev/null 2>&1; then
  chart_path="$here/quorix"
  helm_cmd() { helm "$@"; }
else
  chart_path="/chart"
  helm_cmd() { docker run --rm -v "$here/quorix:/chart:ro" "$HELM_IMAGE" "$@"; }
fi

secure="--set security.enabled=true --set security.tlsSecretName=http-tls --set security.adminPasswordSecret.name=admin"
transport="--set security.transportTlsSecretName=transport-tls"
cm="--set security.enabled=true --set security.certManager.enabled=true --set security.certManager.issuerRef.name=quorix-ca --set security.adminPasswordSecret.name=admin"

for case in \
  "one node|" \
  "three nodes|--set replicaCount=3" \
  "three nodes with security|--set replicaCount=3 $secure $transport" \
  "three nodes with cert-manager|--set replicaCount=3 $cm"; do
  name=${case%%|*}; args=${case#*|}
  echo "== $name"
  # shellcheck disable=SC2086
  helm_cmd lint "$chart_path" $args
  # shellcheck disable=SC2086
  helm_cmd template quorix "$chart_path" --namespace quorix $args > /dev/null
done

echo "== default output omits optional resources and snapshot paths"
default_out=$(helm_cmd template quorix "$chart_path" --set replicaCount=3)
for absent in 'path.repo' 'snapshots' 'QUORIX_ML_MASTER_KEY' 'kind: NetworkPolicy' 'kind: Ingress' \
  'kind: ServiceMonitor' 'kind: PrometheusRule' 'kind: Certificate' \
  'persistentVolumeClaimRetentionPolicy' 'fsGroupChangePolicy'; do
  if echo "$default_out" | grep -qF "$absent"; then
    echo "the default output unexpectedly contains: $absent" >&2; exit 1
  fi
done

echo "== httpGet probes without auth"
for want in 'path: /_quorix/live' 'path: /_quorix/ready' 'scheme: HTTP' 'shutdown.pre_drain_wait: "10s"'; do
  echo "$default_out" | grep -qF "$want" || { echo "default output missing: $want" >&2; exit 1; }
done
# shellcheck disable=SC2086
secure_out=$(helm_cmd template quorix "$chart_path" --set replicaCount=3 $secure $transport)
echo "$secure_out" | grep -qF 'scheme: HTTPS' || { echo "secure output missing scheme: HTTPS" >&2; exit 1; }
if echo "$secure_out" | grep -qE 'quorix health|--password-env'; then
  echo "probes still exec quorix health or read password" >&2; exit 1
fi

echo "== a claim for snapshots"
out=$(helm_cmd template quorix "$chart_path" --set replicaCount=3 --set snapshot.existingClaim=backup --set snapshot.subPath=quorix)
for want in 'path.repo:' 'claimName: backup' 'mountPath: "/var/lib/quorix/snapshots"' 'subPath: "quorix"'; do
  echo "$out" | grep -qF "$want" || { echo "output does not contain: $want" >&2; exit 1; }
done

echo "== the key for the credentials of connectors"
helm_cmd template quorix "$chart_path" --set replicaCount=3 --set ml.masterKeySecret.name=ml-key | grep -A4 'QUORIX_ML_MASTER_KEY' \
  | grep -q 'name: ml-key' || { echo "the secret with the key is not used" >&2; exit 1; }

echo "== time for the recovery"
echo "$default_out" | grep -A8 'startupProbe:' | grep -q 'failureThreshold: 720' || { echo "no startup probe" >&2; exit 1; }

echo "== cert-manager Certificates"
# shellcheck disable=SC2086
cm_out=$(helm_cmd template quorix "$chart_path" --namespace quorix --set replicaCount=3 $cm)
for want in 'kind: Certificate' 'name: quorix-http' 'name: quorix-transport' \
  'secretName: quorix-http-tls' 'secretName: quorix-transport-tls' \
  '"quorix.quorix.svc.cluster.local"' '"quorix-transport"' 'client auth'; do
  echo "$cm_out" | grep -qF "$want" || { echo "cert-manager output missing: $want" >&2; exit 1; }
done

echo "== production options"
# shellcheck disable=SC2086
prod_out=$(helm_cmd template quorix "$chart_path" --namespace quorix --set replicaCount=3 $cm \
  --set 'nodeSelector.disk=nvme' \
  --set 'tolerations[0].key=dedicated' --set 'tolerations[0].value=search' --set 'tolerations[0].effect=NoSchedule' \
  --set 'topologySpreadConstraints[0].maxSkew=1' \
  --set 'topologySpreadConstraints[0].topologyKey=topology.kubernetes.io/zone' \
  --set 'topologySpreadConstraints[0].whenUnsatisfiable=DoNotSchedule' \
  --set 'priorityClassName=high-priority' \
  --set 'podSecurityContext.fsGroupChangePolicy=OnRootMismatch' \
  --set 'persistence.retentionPolicy.whenDeleted=Retain' \
  --set 'persistence.retentionPolicy.whenScaled=Delete' \
  --set 'extraConfig.quorix\.readiness\.catch_up_timeout=15m' \
  --set 'extraConfig.cluster.routing.allocation.disk.watermark.low=80%' \
  --set 'extraEnv[0].name=EXTRA_FLAG' --set 'extraEnv[0].value=1' \
  --set 'extraEnvFrom[0].secretRef.name=extra-secret' \
  --set 'extraVolumes[0].name=extra' --set 'extraVolumes[0].emptyDir={}' \
  --set 'extraVolumeMounts[0].name=extra' --set 'extraVolumeMounts[0].mountPath=/mnt/extra' \
  --set 'initContainers[0].name=init' --set 'initContainers[0].image=busybox:1.37' \
  --set 'extraContainers[0].name=sidecar' --set 'extraContainers[0].image=busybox:1.37' \
  --set 'service.type=LoadBalancer' --set 'service.externalTrafficPolicy=Local' \
  --set 'ingress.enabled=true' --set 'ingress.className=nginx' \
  --set 'ingress.hosts[0].host=quorix.example.com' --set 'ingress.hosts[0].paths[0].path=/' \
  --set 'networkPolicy.enabled=true' \
  --set 'networkPolicy.httpFrom[0].namespaceSelector.matchLabels.access=quorix' \
  --set 'monitoring.serviceMonitor.enabled=true' \
  --set 'monitoring.serviceMonitor.basicAuth.username.name=metrics-auth' \
  --set 'monitoring.serviceMonitor.basicAuth.username.key=username' \
  --set 'monitoring.serviceMonitor.basicAuth.password.name=metrics-auth' \
  --set 'monitoring.serviceMonitor.basicAuth.password.key=password' \
  --set 'monitoring.prometheusRule.enabled=true')
for want in 'kind: Ingress' 'kind: NetworkPolicy' 'kind: ServiceMonitor' 'kind: PrometheusRule' \
  'nodeSelector:' 'tolerations:' 'topologySpreadConstraints:' 'priorityClassName: "high-priority"' \
  'fsGroupChangePolicy: OnRootMismatch' 'persistentVolumeClaimRetentionPolicy:' \
  'quorix.readiness.catch_up_timeout: "15m"' 'cluster.routing.allocation.disk.watermark.low: "80%"' \
  'name: EXTRA_FLAG' 'name: extra-secret' 'mountPath: /mnt/extra' 'initContainers:' 'name: sidecar' \
  'externalTrafficPolicy: Local' 'ingressClassName: nginx' 'protocol: UDP' 'port: 9301' \
  'access: quorix' 'scheme: https' 'QuorixTlsCertExpiringSoon'; do
  echo "$prod_out" | grep -qF "$want" || { echo "prod output missing: $want" >&2; exit 1; }
done

echo "== image.tag defaults to appVersion and validates semver floor and digests"
chart_app_version=$(awk '/^appVersion:/{gsub(/"/,"",$2); print $2}' "$here/quorix/Chart.yaml")
echo "$default_out" | grep -qF "image: \"ghcr.io/emresimseeek/quorix:$chart_app_version\"" || {
  echo "default image did not fall back to appVersion $chart_app_version" >&2; exit 1
}
for ok_tag in 1.1.1 v1.1.1 1.3.0 1.3.0-rc.1 latest k8s-test; do
  helm_cmd template quorix "$chart_path" --set-string "image.tag=$ok_tag" | grep -qF "image: \"ghcr.io/emresimseeek/quorix:$ok_tag\"" || {
    echo "allowed image.tag=$ok_tag did not render" >&2; exit 1
  }
done
sample_digest="sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
helm_cmd template quorix "$chart_path" --set-string "image.tag=$sample_digest" | grep -qF "image: \"ghcr.io/emresimseeek/quorix@$sample_digest\"" || {
  echo "digest image.tag did not render repository@sha256:..." >&2; exit 1
}
helm_cmd template quorix "$chart_path" --set-string "image.tag=1.1.1@$sample_digest" | grep -qF "image: \"ghcr.io/emresimseeek/quorix:1.1.1@$sample_digest\"" || {
  echo "tag@digest image.tag did not render repository:1.1.1@sha256:..." >&2; exit 1
}

echo "== ServiceMonitor verifies TLS by default unless explicitly skipped"
# shellcheck disable=SC2086
sm_default=$(helm_cmd template quorix "$chart_path" --namespace quorix --set replicaCount=3 $cm \
  --set monitoring.serviceMonitor.enabled=true)
echo "$sm_default" | grep -qF 'name: quorix-http-tls' || { echo "ServiceMonitor missing CA secret" >&2; exit 1; }
echo "$sm_default" | grep -qF 'key: ca.crt' || { echo "ServiceMonitor missing ca.crt key" >&2; exit 1; }
echo "$sm_default" | grep -qF 'serverName: "quorix.quorix.svc"' || { echo "ServiceMonitor missing serverName" >&2; exit 1; }
if echo "$sm_default" | grep -qF 'insecureSkipVerify: true'; then
  echo "ServiceMonitor must not set insecureSkipVerify: true by default" >&2; exit 1
fi
# shellcheck disable=SC2086
sm_skip=$(helm_cmd template quorix "$chart_path" --namespace quorix --set replicaCount=3 $cm \
  --set monitoring.serviceMonitor.enabled=true \
  --set monitoring.serviceMonitor.insecureSkipVerify=true)
echo "$sm_skip" | grep -qF 'insecureSkipVerify: true' || { echo "explicit insecureSkipVerify did not render" >&2; exit 1; }

echo "== shutdown grace period boundaries and explicit zero preDrainWaitSeconds"
helm_cmd template quorix "$chart_path" --set replicaCount=3 --set terminationGracePeriodSeconds=90 > /dev/null
helm_cmd template quorix "$chart_path" --set terminationGracePeriodSeconds=55 > /dev/null
zero_wait=$(helm_cmd template quorix "$chart_path" --set shutdown.preDrainWaitSeconds=0 --set terminationGracePeriodSeconds=45)
echo "$zero_wait" | grep -qF 'shutdown.pre_drain_wait: "0s"' || { echo "explicit preDrainWaitSeconds=0 did not render 0s" >&2; exit 1; }

echo "== secret-key list matches config.rs"
repo_root=$(cd "$here/../.." && pwd)
cfg_fn=$(awk '/^fn is_remote_secret_key\(/{f=1} f{print} f&&/^}/{exit}' "$repo_root/crates/quorix-cli/src/config.rs")
tpl_fn=$(awk '/^.*define "quorix.isSecretConfigKey"/{f=1} f{print} f&&/end.*\}\}/{exit}' "$here/quorix/templates/_helpers.tpl")
for lit in 'plugins.ml_commons.master_key' 'cluster.remote.' 'username' 'password' 'api_key' 'headers' 'headers.'; do
  printf '%s\n' "$cfg_fn" | grep -qF "\"$lit\"" || { echo "config.rs is_remote_secret_key missing $lit" >&2; exit 1; }
done
printf '%s\n' "$tpl_fn" | grep -qF '"plugins.ml_commons.master_key"' || { echo "_helpers.tpl missing plugins.ml_commons.master_key" >&2; exit 1; }
printf '%s\n' "$tpl_fn" | grep -qF '^cluster\\.remote\\.[^.]*\\.(' || { echo "_helpers.tpl missing cluster.remote prefix regex" >&2; exit 1; }
printf '%s\n' "$tpl_fn" | grep -qF 'headers(\\..+)?' || { echo "_helpers.tpl missing headers.* wildcard" >&2; exit 1; }
cfg_fields=$(printf '%s\n' "$cfg_fn" | awk -F'"' '/matches!\(field,/{for(i=2;i<=NF;i+=2) print $i}' | sort | paste -sd'|' -)
tpl_fields=$(printf '%s\n' "$tpl_fn" | sed -nE 's/.*\.\(([^"]+)\)\$.*/\1/p' | PAT='(\\..+)?' awk '{p=ENVIRON["PAT"]; i=index($0,p); if(i) $0=substr($0,1,i-1) substr($0,i+length(p)); print}' | tr '|' '\n' | sort | paste -sd'|' -)
[ "$cfg_fields" = "$tpl_fields" ] && [ -n "$cfg_fields" ] || {
  printf 'secret key list mismatch: config.rs=[%s] vs _helpers.tpl=[%s]\n' "$cfg_fields" "$tpl_fields" >&2; exit 1
}

echo "== --reuse-values compatibility with v1.0.8 and v1.1.0 values.yaml"
tmp_root=$(mktemp -d)
trap 'rm -rf "$tmp_root"' EXIT
helm_template_temp() {
  local dir=$1; shift
  if command -v helm >/dev/null 2>&1; then
    helm template quorix "$dir" --namespace quorix "$@"
  else
    local rel=${dir#"$tmp_root/"}
    docker run --rm -v "$tmp_root:/tmpcharts:ro" "$HELM_IMAGE" template quorix "/tmpcharts/$rel" --namespace quorix "$@"
  fi
}
for tag in v1.0.8 v1.1.0; do
  if ! git -C "$repo_root" rev-parse --verify -q "$tag" >/dev/null 2>&1; then
    echo "missing git tag $tag (ensure CI checkout uses fetch-depth: 0)" >&2; exit 1
  fi
  old_dir="$tmp_root/$tag"
  cp -R "$here/quorix" "$old_dir"
  git -C "$repo_root" show "$tag:deploy/helm/quorix/values.yaml" > "$old_dir/values.yaml"
  # Without --set image.tag=..., the old image tag must be refused with upgrade instructions.
  if out=$(helm_template_temp "$old_dir" 2>&1); then
    echo "$tag values rendered without overriding image.tag, but should fail" >&2; exit 1
  fi
  echo "$out" | grep -qF -- '--set image.tag=1.1.1' && echo "$out" | grep -qF -- '--reset-then-reuse-values' || {
    echo "$tag refusal message missing upgrade hint: $out" >&2; exit 1
  }
  # Single-node default and security render cleanly once image.tag is updated.
  helm_template_temp "$old_dir" --set-string image.tag=1.1.1 > /dev/null
  # shellcheck disable=SC2086
  helm_template_temp "$old_dir" --set-string image.tag=1.1.1 $secure > /dev/null
  # Three-node cluster refuses old terminationGracePeriodSeconds: 60 with upgrade instructions.
  if out=$(helm_template_temp "$old_dir" --set replicaCount=3 --set-string image.tag=1.1.1 2>&1); then
    echo "$tag 3-node values rendered with terminationGracePeriodSeconds=60, but should fail" >&2; exit 1
  fi
  echo "$out" | grep -qF -- '--set terminationGracePeriodSeconds=90' || {
    echo "$tag grace period refusal missing hint: $out" >&2; exit 1
  }
  # Three-node default and security render cleanly with updated image.tag and grace period.
  helm_template_temp "$old_dir" --set replicaCount=3 --set-string image.tag=1.1.1 --set terminationGracePeriodSeconds=105 > /dev/null
  # shellcheck disable=SC2086
  helm_template_temp "$old_dir" --set replicaCount=3 --set-string image.tag=1.1.1 --set terminationGracePeriodSeconds=105 $secure $transport > /dev/null
  # Each new feature switched on alone against old values must get valid defaults.
  cm_old=$(helm_template_temp "$old_dir" --set replicaCount=3 --set-string image.tag=1.1.1 --set terminationGracePeriodSeconds=105 \
    --set security.enabled=true --set security.adminPasswordSecret.name=admin \
    --set security.certManager.enabled=true --set security.certManager.issuerRef.name=quorix-ca)
  for want in 'kind: Certificate' 'kind: "ClusterIssuer"' 'group: "cert-manager.io"'; do
    printf '%s\n' "$cm_old" | grep -qF "$want" || { echo "$tag + cert-manager missing: $want" >&2; exit 1; }
  done
  sm_old=$(helm_template_temp "$old_dir" --set-string image.tag=1.1.1 --set monitoring.serviceMonitor.enabled=true)
  for want in 'kind: ServiceMonitor' 'path: "/_prometheus/metrics"' 'interval: 30s' 'scrapeTimeout: 10s'; do
    printf '%s\n' "$sm_old" | grep -qF "$want" || { echo "$tag + serviceMonitor missing: $want" >&2; exit 1; }
  done
  helm_template_temp "$old_dir" --set-string image.tag=1.1.1 --set monitoring.prometheusRule.enabled=true | grep -qF 'kind: PrometheusRule' || {
    echo "$tag + prometheusRule missing kind: PrometheusRule" >&2; exit 1
  }
  helm_template_temp "$old_dir" --set replicaCount=3 --set-string image.tag=1.1.1 --set terminationGracePeriodSeconds=105 --set networkPolicy.enabled=true | grep -qF 'kind: NetworkPolicy' || {
    echo "$tag + networkPolicy missing kind: NetworkPolicy" >&2; exit 1
  }
  helm_template_temp "$old_dir" --set-string image.tag=1.1.1 --set ingress.enabled=true \
    --set 'ingress.hosts[0].host=q.example' --set 'ingress.hosts[0].paths[0].path=/' | grep -qF 'kind: Ingress' || {
    echo "$tag + ingress missing kind: Ingress" >&2; exit 1
  }
done

refused() {
  want=$1; shift
  echo "== must be refused: $*"
  if out=$(helm_cmd template quorix "$chart_path" "$@" 2>&1); then echo "rendered, but should fail" >&2; exit 1; fi
  echo "$out" | grep -q "$want" || { echo "$out" >&2; echo "message does not contain: $want" >&2; exit 1; }
}
refused "replicaCount 2 is refused" --set replicaCount=2
refused "minimum: got 0, want 1" --set replicaCount=0
refused "needs persistence.enabled=true" --set replicaCount=3 --set persistence.enabled=false
refused "requires security.transportTlsSecretName" --set replicaCount=3 $secure
refused "requires security.tlsSecretName" --set security.enabled=true
refused "requires security.enabled=true" --set security.certManager.enabled=true
refused "requires security.certManager.issuerRef.name" --set security.enabled=true --set security.adminPasswordSecret.name=admin --set security.certManager.enabled=true
refused "value must be one of 'Issuer', 'ClusterIssuer'" --set security.enabled=true --set security.adminPasswordSecret.name=admin --set security.certManager.enabled=true --set security.certManager.issuerRef.name=ca --set security.certManager.issuerRef.kind=BadKind
refused "value must be one of 'hard', 'soft', 'none'" --set replicaCount=3 --set cluster.podAntiAffinity=maybe
refused "use an absolute path" --set snapshot.existingClaim=backup --set snapshot.mountPath=backup
refused "must not overlap the data" --set snapshot.existingClaim=backup --set snapshot.mountPath=/var/lib/quorix/data/snapshots
refused "must not overlap the data" --set snapshot.existingClaim=backup --set snapshot.mountPath=/var/lib/quorix
refused "use a relative path" --set snapshot.existingClaim=backup --set snapshot.subPath=../other
refused "must not override chart-managed setting" --set 'extraConfig.cluster\.name=other'
refused "must not override chart-managed setting" --set 'extraConfig.cluster.name=other'
refused "must not override chart-managed setting" --set 'extraConfig.shutdown\.drain_timeout=5s'
refused "terminationGracePeriodSeconds" --set terminationGracePeriodSeconds=40
refused "terminationGracePeriodSeconds" --set replicaCount=3 --set terminationGracePeriodSeconds=89
refused "terminationGracePeriodSeconds" --set terminationGracePeriodSeconds=54
refused "below 1.1.1" --set-string image.tag=1.1.0
refused "below 1.1.1" --set-string image.tag=v1.0.8
refused "below 1.1.1" --set-string image.tag=1.1.1-rc.1
refused "below 1.1.1" --set-string "image.tag=1.1.0@$sample_digest"
refused "not a valid digest" --set-string image.tag=sha256:deadbeef
refused "invalid digest" --set-string image.tag=1.1.1@sha256:deadbeef
refused "extraEnv/extraEnvFrom" --set 'extraConfig.plugins\.ml_commons\.master_key=secret'
refused "extraEnv/extraEnvFrom" --set 'extraConfig.cluster\.remote\.east\.password=secret'
refused "extraEnv/extraEnvFrom" --set 'extraConfig.cluster.remote.east.username=alice'
refused "extraEnv/extraEnvFrom" --set 'extraConfig.cluster.remote.east.api_key=tok'
refused "extraEnv/extraEnvFrom" --set 'extraConfig.cluster.remote.east.headers.authorization=bearer'
refused "extraEnv/extraEnvFrom" --set-string 'extraConfig.cluster\.remote\.prod\.password =secret'
refused "extraEnv/extraEnvFrom" --set-string 'extraConfig."cluster\.remote\.prod\.password"=secret'
refused "extraEnv/extraEnvFrom" --set-string 'extraConfig.cluster\.remote.prod.password =secret'
refused "unsupported characters" --set 'extraConfig.bad key=1'
refused "unsupported characters" --set 'extraConfig.bad:key=1'
refused "empty dot-separated segment" --set 'extraConfig.a\.\.b=1'
refused "duplicate key" --set 'extraConfig.a\.b=1' --set 'extraConfig.a.b=2'
refused "duplicate key" --set 'extraConfig.a\.b=1' --set-string 'extraConfig.a\.b =2'
refused "cannot both be set" --set monitoring.serviceMonitor.enabled=true --set monitoring.serviceMonitor.basicAuth.username.name=a --set monitoring.serviceMonitor.authorization.credentials.name=b
refused "additional properties 'replicaCont' not allowed" --set replicaCont=3
refused "additional properties 'certManger' not allowed" --set security.certManger.enabled=true
echo "ok"
