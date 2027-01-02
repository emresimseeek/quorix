# Kubernetes with Helm

This page covers installing Quorix on Kubernetes 1.25 or newer using the official Helm chart (`oci://ghcr.io/emresimseeek/charts/quorix`, version `1.3.0`). Always write the security choice (`security.enabled`) explicitly.

## Install a single node

Install one Quorix pod with a persistent volume and `security.enabled=false`. Keep the Service as `ClusterIP` or restrict access with a `NetworkPolicy` while security is disabled.

```bash
helm install quorix oci://ghcr.io/emresimseeek/charts/quorix \
  --version 1.3.0 \
  --set security.enabled=false
kubectl rollout status statefulset/quorix
```

## Install a three-node cluster

Install three pods so voting survives one node failure and indices with one replica reach `green`.

```bash
helm install quorix oci://ghcr.io/emresimseeek/charts/quorix \
  --version 1.3.0 \
  --set replicaCount=3 \
  --set security.enabled=false
kubectl rollout status statefulset/quorix
```

The chart refuses `replicaCount: 2`, a cluster without `persistence.enabled=true`, and a cluster with `security.enabled=true` but no transport TLS secret. Use odd voter counts (`3`, `5`).

## Enable security and TLS

Create secrets for the initial `admin` password, the HTTP TLS certificate (`tls.crt`, `tls.key`), and (for clusters) the transport mTLS certificate (`tls.crt`, `tls.key`, `ca.crt`). Every node transport certificate must include `quorix-transport` as a subject alternative name (`security.transportServerName`).

```bash
kubectl create secret generic quorix-admin \
  --from-literal=password='ChangeMe!2026'
kubectl create secret tls quorix-http-tls \
  --cert=http.crt --key=http.key
kubectl create secret generic quorix-transport-tls \
  --from-file=tls.crt=node.crt \
  --from-file=tls.key=node.key \
  --from-file=ca.crt=ca.crt
```

Install the secured three-node cluster referencing those secrets.

```bash
helm install quorix oci://ghcr.io/emresimseeek/charts/quorix \
  --version 1.3.0 \
  --set replicaCount=3 \
  --set security.enabled=true \
  --set security.adminPasswordSecret.name=quorix-admin \
  --set security.tlsSecretName=quorix-http-tls \
  --set security.transportTlsSecretName=quorix-transport-tls
kubectl rollout status statefulset/quorix
```

## Use cert-manager for TLS

To let cert-manager issue and rotate certificates, point `security.certManager.issuerRef` at a CA-backed `ClusterIssuer` or `Issuer` (so the transport secret includes `ca.crt`).

```yaml
replicaCount: 3
security:
  enabled: true
  adminPasswordSecret:
    name: quorix-admin
    key: password
  certManager:
    enabled: true
    issuerRef:
      name: quorix-ca
      kind: ClusterIssuer
```

## Mount a snapshot volume

Create a `ReadWriteMany` PVC for `fs` snapshots in a cluster and pass it to the chart. It is mounted at `/var/lib/quorix/snapshots` and added to `path.repo` on every pod.

```bash
helm upgrade quorix oci://ghcr.io/emresimseeek/charts/quorix \
  --version 1.3.0 \
  --reset-then-reuse-values \
  --set security.enabled=false \
  --set snapshot.existingClaim=quorix-snapshots
```

## Enable Prometheus monitoring

Turn on `ServiceMonitor` and `PrometheusRule` to scrape `/_prometheus/metrics`.

```yaml
monitoring:
  serviceMonitor:
    enabled: true
    namespace: monitoring
    interval: 30s
    scrapeTimeout: 10s
  prometheusRule:
    enabled: true
    namespace: monitoring
```

When `security.enabled: true`, the `ServiceMonitor` defaults to `https` and verifies TLS using `ca.crt` from the HTTP TLS secret.

## Check probes and graceful shutdown

The chart configures three probes on unauthenticated endpoints:

- Startup: `GET /_quorix/live` allows up to one hour (`periodSeconds: 5`, `failureThreshold: 720`) for crash recovery.
- Readiness: `GET /_quorix/ready` returns `200` once the pod has joined its cluster manager and its initial shard copies are in sync, otherwise `503`.
- Liveness: `GET /_quorix/live` returns `200` whenever the HTTP listener is serving, so a node waiting for quorum is removed from the Service rather than restarted.

On `SIGTERM`, each pod marks `/_quorix/ready` as `503`, waits `shutdown.preDrainWaitSeconds` (default `10`), drains HTTP requests for `shutdown.drainTimeoutSeconds` (default `30`), steps down if leader, leaves the cluster, and flushes. `terminationGracePeriodSeconds` defaults to `105` (minimum `preDrainWaitSeconds + drainTimeoutSeconds + 50` for a cluster, `+ 15` for one node).

## Upgrade from one node to three nodes

Raise `replicaCount` to `3`, then delete `quorix-0` once so it restarts with cluster discovery settings while keeping its data volume.

```bash
helm upgrade quorix oci://ghcr.io/emresimseeek/charts/quorix \
  --version 1.3.0 \
  --reuse-values \
  --set replicaCount=3
kubectl delete pod quorix-0
kubectl rollout status statefulset/quorix
```

## Perform a rolling upgrade

Step `cluster.updatePartition` down one pod at a time from `3` to `0`, waiting for rollout completion and `green` cluster health after each step.

```bash
helm upgrade quorix oci://ghcr.io/emresimseeek/charts/quorix \
  --version 1.3.0 \
  --reuse-values \
  --set cluster.updatePartition=2
kubectl rollout status statefulset/quorix
helm upgrade quorix oci://ghcr.io/emresimseeek/charts/quorix \
  --version 1.3.0 \
  --reuse-values \
  --set cluster.updatePartition=1
kubectl rollout status statefulset/quorix
helm upgrade quorix oci://ghcr.io/emresimseeek/charts/quorix \
  --version 1.3.0 \
  --reuse-values \
  --set cluster.updatePartition=0
kubectl rollout status statefulset/quorix
```

See [deploy/README.md](../deploy/README.md#kubernetes-in-production) for a full production `values.yaml` example and volume expansion steps.
