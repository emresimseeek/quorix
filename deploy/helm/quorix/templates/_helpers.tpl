{{/*
Common chart helpers.
*/}}
{{- define "quorix.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "quorix.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- $name := default .Chart.Name .Values.nameOverride -}}
{{- if contains $name .Release.Name -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{- define "quorix.labels" -}}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
app.kubernetes.io/name: {{ include "quorix.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}

{{- define "quorix.selectorLabels" -}}
app.kubernetes.io/name: {{ include "quorix.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "quorix.imageTag" -}}
{{- default .Chart.AppVersion (.Values.image | default dict).tag -}}
{{- end -}}

{{- define "quorix.image" -}}
{{- $repo := .Values.image.repository -}}
{{- $tag := include "quorix.imageTag" . -}}
{{- if hasPrefix "sha256:" $tag -}}
  {{- printf "%s@%s" $repo $tag -}}
{{- else -}}
  {{- printf "%s:%s" $repo $tag -}}
{{- end -}}
{{- end -}}

{{- define "quorix.httpTlsSecretName" -}}
{{- $sec := .Values.security | default dict -}}
{{- if $sec.tlsSecretName -}}
{{- $sec.tlsSecretName -}}
{{- else -}}
{{- printf "%s-http-tls" (include "quorix.fullname" .) -}}
{{- end -}}
{{- end -}}

{{- define "quorix.transportTlsSecretName" -}}
{{- $sec := .Values.security | default dict -}}
{{- if $sec.transportTlsSecretName -}}
{{- $sec.transportTlsSecretName -}}
{{- else -}}
{{- printf "%s-transport-tls" (include "quorix.fullname" .) -}}
{{- end -}}
{{- end -}}

{{/*
Normalizes one extraConfig key segment the same way crates/quorix-cli/src/config.rs parses keys
(trim whitespace, strip one pair of matching outer quotes, trim again), then restricts characters
to [A-Za-z0-9._*-] and refuses empty dot-separated segments.
*/}}
{{- define "quorix.normalizeConfigKey" -}}
{{- $s := trim . -}}
{{- if and (ge (len $s) 2) (or (and (hasPrefix "\"" $s) (hasSuffix "\"" $s)) (and (hasPrefix "'" $s) (hasSuffix "'" $s))) -}}
  {{- $s = substr 1 (int (sub (len $s) 1)) $s | trim -}}
{{- end -}}
{{- if not $s -}}
  {{- fail (printf "extraConfig contains an empty key (%q)" .) -}}
{{- end -}}
{{- if not (regexMatch "^[A-Za-z0-9._*-]+$" $s) -}}
  {{- fail (printf "extraConfig key %q contains unsupported characters (allowed: A-Za-z0-9._*-)" .) -}}
{{- end -}}
{{- if or (hasPrefix "." $s) (hasSuffix "." $s) (contains ".." $s) -}}
  {{- fail (printf "extraConfig key %q contains an empty dot-separated segment" .) -}}
{{- end -}}
{{- $s -}}
{{- end -}}

{{/*
Flattens nested maps in extraConfig into normalized dotted keys (dict of key -> value) so
reserved-key, secret-key, duplicate-key validation and configmap rendering handle dotted, nested,
and mixed YAML forms identically.
*/}}
{{- define "quorix.flattenConfig" -}}
{{- $prefix := .prefix -}}
{{- $out := .out -}}
{{- range $k, $v := .map -}}
  {{- $norm := include "quorix.normalizeConfigKey" (toString $k) -}}
  {{- $full := ternary (printf "%s.%s" $prefix $norm) $norm (ne $prefix "") -}}
  {{- if kindIs "map" $v -}}
    {{- include "quorix.flattenConfig" (dict "prefix" $full "map" $v "out" $out) -}}
  {{- else -}}
    {{- if hasKey $out $full -}}
      {{- fail (printf "extraConfig contains duplicate key %q after normalization" $full) -}}
    {{- end -}}
    {{- $_ := set $out $full $v -}}
  {{- end -}}
{{- end -}}
{{- end -}}

{{/*
Keys managed directly by the chart in quorix.yml or StatefulSet -E arguments.
*/}}
{{- define "quorix.reservedConfigKeys" -}}
{{- toJson (list
  "cluster.name"
  "node.name"
  "node.roles"
  "network.host"
  "http.port"
  "path.data"
  "path.repo"
  "transport.port"
  "transport.control_port"
  "transport.publish_host"
  "discovery.seed_hosts"
  "cluster.initial_cluster_manager_nodes"
  "plugins.security.disabled"
  "plugins.security.ssl.http.enabled"
  "plugins.security.ssl.http.pemcert_filepath"
  "plugins.security.ssl.http.pemkey_filepath"
  "http.tls.enabled"
  "http.tls.cert"
  "http.tls.key"
  "transport.tls.enabled"
  "transport.tls.cert"
  "transport.tls.key"
  "transport.tls.ca"
  "transport.tls.server_name"
  "quorix.insecure.allow_remote"
  "shutdown.pre_drain_wait"
  "shutdown.drain_timeout"
) -}}
{{- end -}}

{{/*
Returns "true" when a flattened quorix.yml key holds secret credentials (kept in sync with
is_remote_secret_key in crates/quorix-cli/src/config.rs by deploy/helm/check.sh).
*/}}
{{- define "quorix.isSecretConfigKey" -}}
{{- if or (eq . "plugins.ml_commons.master_key") (regexMatch "^cluster\\.remote\\.[^.]*\\.(username|password|api_key|headers(\\..+)?)$" .) -}}
true
{{- end -}}
{{- end -}}

{{/*
Refuses values that cannot work. Included once from the StatefulSet. All accesses to values added
after 1.0.8 are nil-safe so `helm upgrade --reuse-values` renders cleanly.
*/}}
{{- define "quorix.validate" -}}
{{- $n := int .Values.replicaCount -}}
{{- if lt $n 1 -}}
{{- fail (printf "replicaCount is %d: use 1 for a single node or 3 or more for a cluster" $n) -}}
{{- end -}}
{{- if eq $n 2 -}}
{{- fail "replicaCount 2 is refused: a cluster of two nodes has no majority when one of them is down. Use 1 (a single node) or 3 or more" -}}
{{- end -}}
{{- $tag := include "quorix.imageTag" . -}}
{{- $tagPart := $tag -}}
{{- if contains "@" $tag -}}
  {{- $parts := splitList "@" $tag -}}
  {{- if ne (len $parts) 2 -}}
    {{- fail (printf "image.tag %q must have at most one @sha256:... digest" $tag) -}}
  {{- end -}}
  {{- $tagPart = index $parts 0 -}}
  {{- $digestPart := index $parts 1 -}}
  {{- if not (regexMatch "^sha256:[0-9a-f]{64}$" $digestPart) -}}
    {{- fail (printf "image.tag %q has invalid digest %q (expected sha256:<64 lowercase hex chars>)" $tag $digestPart) -}}
  {{- end -}}
{{- else if hasPrefix "sha256:" $tag -}}
  {{- if not (regexMatch "^sha256:[0-9a-f]{64}$" $tag) -}}
    {{- fail (printf "image.tag %q is not a valid digest (expected sha256:<64 lowercase hex chars>)" $tag) -}}
  {{- end -}}
  {{- $tagPart = "" -}}
{{- end -}}
{{- if and $tagPart (regexMatch "^v?[0-9]+\\.[0-9]+\\.[0-9]+(-[0-9A-Za-z.-]+)?(\\+[0-9A-Za-z.-]+)?$" $tagPart) -}}
  {{- $sv := semver $tagPart -}}
  {{- $below := or (lt (int $sv.Major) 1) (and (eq (int $sv.Major) 1) (lt (int $sv.Minor) 1)) (and (eq (int $sv.Major) 1) (eq (int $sv.Minor) 1) (lt (int $sv.Patch) 1)) (and (eq (int $sv.Major) 1) (eq (int $sv.Minor) 1) (eq (int $sv.Patch) 1) (ne $sv.Prerelease "")) -}}
  {{- if $below -}}
    {{- fail (printf "image.tag %q is below 1.1.1 and does not serve /_quorix/live or /_quorix/ready; pass --set image.tag=1.1.1 (or newer) or use --reset-then-reuse-values" $tag) -}}
  {{- end -}}
{{- end -}}
{{- $sec := .Values.security | default dict -}}
{{- $cm := $sec.certManager | default dict -}}
{{- $issuer := $cm.issuerRef | default dict -}}
{{- $issuerKind := $issuer.kind | default "ClusterIssuer" -}}
{{- $adminSecret := $sec.adminPasswordSecret | default dict -}}
{{- if $cm.enabled -}}
{{- if not $sec.enabled -}}
{{- fail "security.certManager.enabled=true requires security.enabled=true" -}}
{{- end -}}
{{- if not $issuer.name -}}
{{- fail "security.certManager.enabled=true requires security.certManager.issuerRef.name" -}}
{{- end -}}
{{- if not (has $issuerKind (list "Issuer" "ClusterIssuer")) -}}
{{- fail (printf "security.certManager.issuerRef.kind is %q: use Issuer or ClusterIssuer" $issuerKind) -}}
{{- end -}}
{{- end -}}
{{- if and $sec.enabled (not $cm.enabled) (not $sec.tlsSecretName) -}}
{{- fail "security.enabled=true requires security.tlsSecretName" -}}
{{- end -}}
{{- if and $sec.enabled (not $adminSecret.name) -}}
{{- fail "security.enabled=true requires security.adminPasswordSecret.name" -}}
{{- end -}}
{{- $snapshot := .Values.snapshot | default dict -}}
{{- if $snapshot.existingClaim -}}
{{- $path := trimSuffix "/" $snapshot.mountPath -}}
{{- if or (not (hasPrefix "/" $path)) (contains ".." $path) -}}
{{- fail (printf "snapshot.mountPath is %q: use an absolute path without .." $snapshot.mountPath) -}}
{{- end -}}
{{- if or (hasPrefix "/var/lib/quorix/data/" (printf "%s/" $path)) (hasPrefix "/etc/quorix/" (printf "%s/" $path)) (hasPrefix (printf "%s/" $path) "/var/lib/quorix/data/") -}}
{{- fail (printf "snapshot.mountPath is %q: it must not overlap the data or the configuration of the node" $snapshot.mountPath) -}}
{{- end -}}
{{- if or (hasPrefix "/" $snapshot.subPath) (contains ".." $snapshot.subPath) -}}
{{- fail (printf "snapshot.subPath is %q: use a relative path without .." $snapshot.subPath) -}}
{{- end -}}
{{- end -}}
{{- $persistence := .Values.persistence | default dict -}}
{{- $clusterCfg := .Values.cluster | default dict -}}
{{- if ge $n 3 -}}
{{- if not $persistence.enabled -}}
{{- fail "a cluster (replicaCount of 3 or more) needs persistence.enabled=true: a node that loses its data directory comes back as a new node and its copies are lost" -}}
{{- end -}}
{{- if and $sec.enabled (not $cm.enabled) (not $sec.transportTlsSecretName) -}}
{{- fail "a cluster with security.enabled=true requires security.transportTlsSecretName (tls.crt, tls.key, ca.crt): nodes would otherwise accept any peer" -}}
{{- end -}}
{{- if not (has $clusterCfg.podAntiAffinity (list "hard" "soft" "none")) -}}
{{- fail (printf "cluster.podAntiAffinity is %q: use hard, soft or none" $clusterCfg.podAntiAffinity) -}}
{{- end -}}
{{- end -}}
{{- if .Values.extraConfig -}}
{{- $flat := dict -}}
{{- include "quorix.flattenConfig" (dict "prefix" "" "map" .Values.extraConfig "out" $flat) -}}
{{- $reserved := include "quorix.reservedConfigKeys" . | fromJsonArray -}}
{{- range $k := keys $flat | sortAlpha -}}
  {{- if has $k $reserved -}}
    {{- fail (printf "extraConfig must not override chart-managed setting %q" $k) -}}
  {{- end -}}
  {{- if include "quorix.isSecretConfigKey" $k -}}
    {{- fail (printf "extraConfig must not contain secret setting %q (ConfigMaps are plain text); pass secrets via extraEnv/extraEnvFrom from a Secret (or ml.masterKeySecret for the ML master key)" $k) -}}
  {{- end -}}
{{- end -}}
{{- end -}}
{{- $shutdown := .Values.shutdown | default dict -}}
{{- $preDrain := int (ternary 10 $shutdown.preDrainWaitSeconds (kindIs "invalid" $shutdown.preDrainWaitSeconds)) -}}
{{- $drainTimeout := int (ternary 30 $shutdown.drainTimeoutSeconds (kindIs "invalid" $shutdown.drainTimeoutSeconds)) -}}
{{- $minExtra := ternary 50 15 (ge $n 3) -}}
{{- $minGrace := add (add $preDrain $drainTimeout) $minExtra -}}
{{- if lt (int .Values.terminationGracePeriodSeconds) (int $minGrace) -}}
{{- fail (printf "terminationGracePeriodSeconds (%d) must be at least %d (shutdown.preDrainWaitSeconds + shutdown.drainTimeoutSeconds + %d); pass --set terminationGracePeriodSeconds=%d (or higher) or use --reset-then-reuse-values" (int .Values.terminationGracePeriodSeconds) (int $minGrace) $minExtra (int $minGrace)) -}}
{{- end -}}
{{- $monitoring := .Values.monitoring | default dict -}}
{{- $sm := $monitoring.serviceMonitor | default dict -}}
{{- if and $sm.basicAuth $sm.authorization -}}
{{- fail "monitoring.serviceMonitor.basicAuth and monitoring.serviceMonitor.authorization cannot both be set" -}}
{{- end -}}
{{- $retention := $persistence.retentionPolicy | default dict -}}
{{- if and $retention.whenDeleted (not (has $retention.whenDeleted (list "Retain" "Delete"))) -}}
{{- fail (printf "persistence.retentionPolicy.whenDeleted is %q: use Retain or Delete" $retention.whenDeleted) -}}
{{- end -}}
{{- if and $retention.whenScaled (not (has $retention.whenScaled (list "Retain" "Delete"))) -}}
{{- fail (printf "persistence.retentionPolicy.whenScaled is %q: use Retain or Delete" $retention.whenScaled) -}}
{{- end -}}
{{- end -}}

{{/*
Names of the first (up to three) pods: the nodes that found the cluster and that new nodes ask first.
They do not change when the cluster grows, so growing it does not restart the other pods.
*/}}
{{- define "quorix.firstPods" -}}
{{- $full := include "quorix.fullname" . -}}
{{- $n := min (int .Values.replicaCount) 3 -}}
{{- range $i := until (int $n) }}
- {{ printf "%s-%d" $full $i }}
{{- end }}
{{- end -}}

{{- define "quorix.seedHosts" -}}
{{- $full := include "quorix.fullname" . -}}
{{- $ns := .Release.Namespace -}}
{{- $n := min (int .Values.replicaCount) 3 -}}
{{- $clusterCfg := .Values.cluster | default dict -}}
{{- range $i := until (int $n) }}
- {{ printf "%s-%d.%s-headless.%s.svc:%d" $full $i $full $ns (int $clusterCfg.controlPort) | quote }}
{{- end }}
{{- end -}}
