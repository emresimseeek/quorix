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

{{/*
Refuses values that cannot work. Included once from the StatefulSet.
*/}}
{{- define "quorix.validate" -}}
{{- $n := int .Values.replicaCount -}}
{{- if lt $n 1 -}}
{{- fail (printf "replicaCount is %d: use 1 for a single node or 3 or more for a cluster" $n) -}}
{{- end -}}
{{- if eq $n 2 -}}
{{- fail "replicaCount 2 is refused: a cluster of two nodes has no majority when one of them is down. Use 1 (a single node) or 3 or more" -}}
{{- end -}}
{{- if and .Values.security.enabled (not .Values.security.tlsSecretName) -}}
{{- fail "security.enabled=true requires security.tlsSecretName" -}}
{{- end -}}
{{- if and .Values.security.enabled (not .Values.security.adminPasswordSecret.name) -}}
{{- fail "security.enabled=true requires security.adminPasswordSecret.name" -}}
{{- end -}}
{{- if .Values.snapshot.existingClaim -}}
{{- $path := trimSuffix "/" .Values.snapshot.mountPath -}}
{{- if or (not (hasPrefix "/" $path)) (contains ".." $path) -}}
{{- fail (printf "snapshot.mountPath is %q: use an absolute path without .." .Values.snapshot.mountPath) -}}
{{- end -}}
{{- if or (hasPrefix "/var/lib/quorix/data/" (printf "%s/" $path)) (hasPrefix "/etc/quorix/" (printf "%s/" $path)) (hasPrefix (printf "%s/" $path) "/var/lib/quorix/data/") -}}
{{- fail (printf "snapshot.mountPath is %q: it must not overlap the data or the configuration of the node" .Values.snapshot.mountPath) -}}
{{- end -}}
{{- if or (hasPrefix "/" .Values.snapshot.subPath) (contains ".." .Values.snapshot.subPath) -}}
{{- fail (printf "snapshot.subPath is %q: use a relative path without .." .Values.snapshot.subPath) -}}
{{- end -}}
{{- end -}}
{{- if ge $n 3 -}}
{{- if not .Values.persistence.enabled -}}
{{- fail "a cluster (replicaCount of 3 or more) needs persistence.enabled=true: a node that loses its data directory comes back as a new node and its copies are lost" -}}
{{- end -}}
{{- if and .Values.security.enabled (not .Values.security.transportTlsSecretName) -}}
{{- fail "a cluster with security.enabled=true requires security.transportTlsSecretName (tls.crt, tls.key, ca.crt): nodes would otherwise accept any peer" -}}
{{- end -}}
{{- if not (has .Values.cluster.podAntiAffinity (list "hard" "soft" "none")) -}}
{{- fail (printf "cluster.podAntiAffinity is %q: use hard, soft or none" .Values.cluster.podAntiAffinity) -}}
{{- end -}}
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
{{- range $i := until (int $n) }}
- {{ printf "%s-%d.%s-headless.%s.svc:%d" $full $i $full $ns (int $.Values.cluster.controlPort) | quote }}
{{- end }}
{{- end -}}
