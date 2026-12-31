# Running a Quorix cluster

A cluster is three or more Quorix nodes that share the cluster state and keep copies of each other's
indices. This guide starts one with Docker Compose, plain processes or Helm, and shows how to add, remove
and replace nodes, restart them, and what happens when nodes fail.

## What to know first

- **Multi-shard indices are split across nodes.** New indices (and data stream backing indices) with
  `number_of_shards > 1` get one engine per shard. With `number_of_replicas: r`, each shard has `r + 1`
  copies, each on a different data node. The cluster as a whole needs `(r + 1)` times the data size; a
  single node only needs disk and memory for the shards it holds. Unsplit indices created before 1.0.6 keep
  every copy whole until converted with `POST /{index}/_convert_shards`, so one node must hold a whole copy
  of those.
- **Each shard has its own engine and WAL.** Every shard copy preallocates a `4 MiB` write-ahead log file
  (keeping up to `2` retired files for recycling) and shares the node's write-buffer budget (by default
  `1/24` of the node memory limit, between `4 MiB` and `256 MiB`). Many small shards cost memory and disk,
  so use one shard for small indices.
- **Copies go to the nodes that hold the fewest.** A new shard copy (or a whole copy of an unsplit index)
  takes the data nodes with the fewest copies (ties go to the node that joined first), and its primary the
  one with the fewest primaries. The decision is kept in the cluster state, so a copy moves only for a
  reason: a node joins, copies become uneven, a node is excluded, or you ask for it. When a data node joins,
  or the nodes hold unit counts that differ by two or more, shard copies (or whole copies for unsplit
  indices) move from the fullest to the emptiest node until they differ by less than two. A move builds the
  copy on the new node first and drops the old one only when it is in sync, so no shard or index has fewer
  copies while it moves. At most `cluster.routing.allocation.cluster_concurrent_rebalance` (default 2) moves
  run at the same time. `cluster.routing.rebalance.enable` and `cluster.routing.allocation.allow_rebalance`
  work as in OpenSearch.
- **Background jobs run on the cluster manager** and work on indices of any node: index state management,
  snapshot management, rollups, transforms, monitors and anomaly detectors read and write an index that has
  no copy on the manager through the same node-to-node requests as a client request. With security on, a
  job acts with the roles of the user who created it, and a job without a user acts as the node itself;
  no client can take that identity. Their definitions and results are part of the cluster state, so every
  node shows the same, and the next cluster manager continues where the last one stopped; real-time anomaly
  detectors keep best-effort checkpoints in `.opendistro-anomaly-checkpoints` and replay up to the last `40`
  completed windows (`64` cap) after a restart or manager change, while interrupted historical analyses end
  as `STOPPED` as in OpenSearch 3.10.1.
- **The default is one replica**, so a single node shows `yellow`: the second copy has no node. With three
  nodes it is `green`.
- **Disk watermarks (`85%` / `90%` / `95%`).** Each node probes every distinct `path.data` volume (not the container root) in the background and reports the cached readings and shard sizes to the cluster manager. A node without a cluster (`replicaCount: 1`) checks its own volumes every 30 seconds and applies the same flood-stage and create-index blocks. The values of `quorix.yml` (the chart's `extraConfig`) are the defaults; `PUT /_cluster/settings` replaces them. Above `85%` (`low`), no new replicas or existing-index moves are placed there (fresh empty primaries are still allowed); above `90%` (`high`), the leader evacuates copies whose size is known toward nodes that stay below `85%` after incoming moves, and if all data nodes are at or above `90%`, creating new indices is blocked via transient `cluster.blocks.create_index` until space returns; at `95%` (`flood_stage`), every index with a copy on that node becomes `read_only_allow_delete` (`429` on writes, `DELETE` still works) and clears automatically below `90%`. Any `index.blocks.read_only_allow_delete` block (including one set manually) is cleared automatically once every hosting node reports disk usage below `high`. **Before upgrading from 1.2.1:** check Docker, Helm, or kind volume usage, because any volume above `95%` turns its indices read-only once all nodes run this version.
- **A majority must be reachable.** Nodes with the role `cluster_manager` (the default) vote. The cluster
  changes its state and accepts writes while more than half of the voters answer. Three voters survive one
  failure, five survive two. Two voters survive none, which is why a Helm release with two nodes is
  refused. Keep the number of voters odd.
- **Any node answers any request.** A request goes on to the node that holds the data, and a search over
  indices that live on different nodes is merged. Point clients at several nodes or at a load balancer.
- Nodes talk to each other on `transport.port` (9300, bulk and search traffic) and
  `transport.control_port` (9301, voting, cluster state, joining), both UDP and TCP. Open them between the
  nodes only.

## Start three nodes

### Docker Compose

```bash
docker compose -f docker/compose.cluster.yml up -d --wait
curl -s 'http://127.0.0.1:9200/_cluster/health?wait_for_status=green&timeout=120s&pretty'
```

`--wait` returns when all three containers report that they found their cluster manager. The nodes are
reachable from this machine only, on `127.0.0.1:9200`, `9201` and `9202`. Each has its own volume and a
2 GiB memory limit. `docker compose -f docker/compose.cluster.yml down` keeps the volumes, `down -v`
deletes the data. The nodes run the released image
`ghcr.io/emresimseeek/quorix:1.3.0`; to use another one, set `QUORIX_IMAGE`.

### Plain processes

On each host, a `quorix.yml` like this (change `node.name` and `transport.publish_host`):

```yaml
cluster.name: quorix-cluster
node.name: node-a
network.host: 10.0.0.1                 # the address of this host
quorix.insecure.allow_remote: true     # only on a private network; see Security
transport.publish_host: node-a         # a name the other nodes can resolve
discovery.seed_hosts: [node-a, node-b, node-c]
cluster.initial_cluster_manager_nodes: [node-a, node-b, node-c]
path.data: /var/lib/quorix/data
```

```bash
quorix --config quorix.yml
```

The nodes may start in any order. The node whose name sorts first founds the cluster as soon as all three
answer. `cluster.initial_cluster_manager_nodes` is only used while no cluster exists, so leave it in the file
or take it out after the first start. To try a cluster on one machine, give each process its own ports and
data directory, and list the control ports in the seeds:

```bash
for n in 1 2 3; do
  quorix -E node.name=node-$n -E path.data=./data$n -E http.port=920$n \
    -E transport.port=930$n -E transport.control_port=940$n -E transport.publish_host=localhost \
    -E discovery.seed_hosts=localhost:9401,localhost:9402,localhost:9403 \
    -E cluster.initial_cluster_manager_nodes=node-1,node-2,node-3 &
done
```

### Kubernetes (Helm)

```bash
helm install quorix oci://ghcr.io/emresimseeek/charts/quorix --version 1.3.0 --set replicaCount=3
kubectl rollout status statefulset/quorix
```

The chart is published with every release since 1.1.0, with the same version as the image. From a copy of the repository use
`deploy/helm/quorix` in place of the `oci://` address, as the examples below do.

`replicaCount` is `1` (default, one node, nothing else changes) or `3` and more. The chart refuses `2`, a
cluster without persistent volumes, and a cluster with security but without transport certificates. It creates:

- a StatefulSet that starts all pods together, so the founding node does not wait for a pod that waits for it;
- a headless service that also lists pods that are not ready, which is how the nodes find each other
  (`discovery.seed_hosts` and `cluster.initial_cluster_manager_nodes` name the first three pods);
- pod anti-affinity (`cluster.podAntiAffinity`: `hard`, `soft` or `none`; with `hard`, a pod stays pending
  when no separate Kubernetes node is free) and a PodDisruptionBudget that allows one pod to be down;
- a startup probe that gives a node one hour to recover its data after a crash (`probes.startup`);
- a readiness probe on `GET /_quorix/ready` (no authentication, empty body, `200` / `503`) that
  passes once the node has found its cluster manager and, after a restart, once the open shard
  copies assigned to it at join time have caught up (skipping closed indices, copies blocked by
  `allocation.enable: none` or `new_primaries` when not in sync, and replicas under
  `allocation.enable: primaries` when another node holds the primary; the
  `quorix.readiness.catch_up_timeout` timer, default `30m`, starts at process startup before the
  join, and on expiry reports ready as long as the node has joined and logs what is pending), and
  then stays tied only to knowing the cluster manager so one lost node never drops the others from
  the Service;
- a liveness probe on `GET /_quorix/live` (no authentication, empty body), so a node that waits for
  a majority is taken out of the Service but not restarted;
- a 10 s pre-drain wait (`shutdown.pre_drain_wait`) after flipping `/_quorix/ready` to `503`, a 30 s
  HTTP drain (`shutdown.drain_timeout`), and a 105 s `terminationGracePeriodSeconds` that leaves room
  for leader handover (`5 s`), cluster leave (`10 s`), Raft and transport stop (`20 s`), and flush
  (`30 s` default headroom; chart minimum is `preDrainWait + drainTimeout + 50` for a cluster or
  `+ 15` for a single node).

Every pod is a voter; use 3 or 5. `quorix health --joined` stays available for Compose and older
charts. The chart supports Kubernetes 1.25 and newer (`persistence.retentionPolicy` requires 1.27+
beta / 1.32+ GA). A single-node release can be raised to three, and the first pod keeps its
data. Kubernetes does not restart that pod by itself: the new pods are not ready before they have found it,
and it does not listen for them before it is restarted. So delete it once after the upgrade:

```bash
helm upgrade quorix deploy/helm/quorix --reuse-values --set replicaCount=3
kubectl delete pod quorix-0
kubectl rollout status statefulset/quorix
```

Render and check the chart with `sh deploy/helm/check.sh` (uses `helm` on `PATH` or a pinned Docker image).
`bash deploy/helm/test-k8s.sh` installs it on a throwaway Kubernetes cluster in Docker.

## Kubernetes in production

Minimum Kubernetes version: **1.25** (`networking.k8s.io/v1` `NetworkPolicy` and `Ingress`,
`policy/v1` `PodDisruptionBudget`, `fsGroupChangePolicy`). `persistence.retentionPolicy` requires
Kubernetes 1.27+ (beta, enabled by default) or 1.32+ (GA). Graceful shutdown uses the node setting
`shutdown.pre_drain_wait` rather than `preStop.sleep`, so it works on every supported Kubernetes
version without relying on container binaries.

### Complete values example

Create the prerequisites first: a `ReadWriteMany` PVC `quorix-snapshots`, a Secret `quorix-admin`
with key `password`, a Secret `quorix-ml-key` with key `key`, a CA-backed cert-manager
`ClusterIssuer` named `quorix-ca` (a CA-backed issuer is needed so the transport Secret includes
`ca.crt`), and a Secret `quorix-metrics-auth` (in the `monitoring` namespace) for scraping
`/_prometheus/metrics`.

```yaml
replicaCount: 3
clusterName: prod-search

nodeSelector:
  workload: search
tolerations:
  - key: dedicated
    value: search
    effect: NoSchedule
topologySpreadConstraints:
  - maxSkew: 1
    topologyKey: topology.kubernetes.io/zone
    whenUnsatisfiable: DoNotSchedule
    labelSelector:
      matchLabels:
        app.kubernetes.io/name: quorix
        app.kubernetes.io/instance: quorix
priorityClassName: prod-stateful

podSecurityContext:
  fsGroup: 65532
  fsGroupChangePolicy: OnRootMismatch
  runAsNonRoot: true
  runAsUser: 65532
  runAsGroup: 65532
  seccompProfile:
    type: RuntimeDefault

resources:
  requests:
    cpu: "2"
    memory: 4Gi
  limits:
    memory: 8Gi

persistence:
  enabled: true
  storageClass: fast-ssd
  size: 100Gi
  retentionPolicy:
    whenDeleted: Retain
    whenScaled: Retain

snapshot:
  existingClaim: quorix-snapshots
  mountPath: /var/lib/quorix/snapshots
  subPath: prod-search

security:
  enabled: true
  transportServerName: quorix-transport
  adminPasswordSecret:
    name: quorix-admin
    key: password
  certManager:
    enabled: true
    issuerRef:
      name: quorix-ca
      kind: ClusterIssuer
    duration: 2160h
    renewBefore: 360h
    privateKey:
      algorithm: ECDSA
      size: 256
      rotationPolicy: Always

ml:
  masterKeySecret:
    name: quorix-ml-key
    key: key

extraConfig:
  quorix.readiness.catch_up_timeout: 30m
  cluster.routing.allocation.disk.watermark.low: "85%"
  cluster.routing.allocation.disk.watermark.high: "90%"
  cluster.routing.allocation.disk.watermark.flood_stage: "95%"

networkPolicy:
  enabled: true
  httpFrom:
    - namespaceSelector:
        matchLabels:
          kubernetes.io/metadata.name: app
  extraIngress:
    - from:
        - namespaceSelector:
            matchLabels:
              kubernetes.io/metadata.name: monitoring
      ports:
        - protocol: TCP
          port: 9200

monitoring:
  serviceMonitor:
    enabled: true
    namespace: monitoring
    interval: 30s
    scrapeTimeout: 10s
    scheme: https
    tlsConfig:
      ca:
        secret:
          name: quorix-ca-public
          key: ca.crt
      serverName: quorix.quorix.svc.cluster.local
    basicAuth:
      username:
        name: quorix-metrics-auth
        key: username
      password:
        name: quorix-metrics-auth
        key: password
  prometheusRule:
    enabled: true
    namespace: monitoring

shutdown:
  preDrainWaitSeconds: 10
  drainTimeoutSeconds: 30
terminationGracePeriodSeconds: 105
```

When `monitoring.serviceMonitor.enabled=true` and `scheme` is `https`, the chart verifies TLS by
default using `ca.crt` from the HTTP TLS Secret and the Service DNS name (`<fullname>.<namespace>.svc`);
set `insecureSkipVerify: true` only if you explicitly want to skip certificate verification. When the
`ServiceMonitor` lives in a different namespace from Quorix, copy the CA Secret there and set
`monitoring.serviceMonitor.tlsConfig`. Secret keys (`plugins.ml_commons.master_key` and
`cluster.remote.<alias>.username|password|api_key|headers|headers.*`) are refused in `extraConfig`
because ConfigMaps are plain text; pass secrets through `extraEnv`/`extraEnvFrom` from a Secret (or
`ml.masterKeySecret` for the ML master key).

```bash
helm install quorix deploy/helm/quorix -n quorix --create-namespace -f values-prod.yaml
```

The node checks HTTP and transport certificate files every 30 s (check interval) by content,
detecting Kubernetes symlink rotations, reloads leaf certificates without restarting, and exposes
remaining lifetime as `quorix_tls_cert_expiry_seconds{cluster,node,listener}`. A broken, unreadable,
oversized (> 4 MiB), or mismatched file is logged and leaves the active certificate running.
Rotating or failing to read the CA bundle (`ca.crt`) logs a warning; a new CA requires a rolling
restart to pick up the new trust root.

### Sizing from measured numbers

Measured with 1.1.0, 15 GB of JSON and a container with 4 CPUs and 6 GB:

- **Process memory:** 0.5 GB at rest and while searching and writing, 1.8 GB at the peak of a fast load. The rest of the
  container memory limit serves as page cache for segments and doc values.
- **Disk per full copy:** 9.4 GB for data that 1.1.0 loaded. The same data loaded by 1.0.8 takes 11.8 GB, and up to 17.3 GB until
  its segments have been merged (`POST /<index>/_forcemerge` gives the space back).
- **Cluster total:** multiply per-copy disk by `(number_of_replicas + 1)` across data nodes, plus
  headroom for merges and the `4 MiB` WAL files (with up to `2` retired files per shard copy).
- **Memory limit:** keep container `limits.memory` above the 1.8 GB peak load per 15 GB-scale
  shard load plus the page cache headroom you need for working-set queries; leave
  `resources.requests.memory` close to `limits.memory` for predictable scheduling.

### Upgrade

1. Take a snapshot and verify the repository on every node (see [Backup](#backup)).
2. Check that `values.schema.json` accepts your values file and that immutable StatefulSet fields
   (`serviceName`, `podManagementPolicy`, `selector`, `volumeClaimTemplates`) are unchanged:
   `helm template quorix deploy/helm/quorix -n quorix -f values-prod.yaml`.
   Because `image.tag` defaults to `Chart.yaml`'s `appVersion` (`1.3.0`) and tags below `1.1.1` do
   not serve `/_quorix/live` or `/_quorix/ready`, upgrading from `1.0.8` or `1.1.0` with
   `--reuse-values` refuses the old stored image tag (and for clusters, the old
   `terminationGracePeriodSeconds: 60`). Pass
   `--set image.tag=1.1.1 --set terminationGracePeriodSeconds=105` with `--reuse-values`, or use
   `--reset-then-reuse-values`.
3. Upgrade one pod at a time with `cluster.updatePartition`:
   `helm upgrade quorix deploy/helm/quorix -n quorix -f values-prod.yaml --set cluster.updatePartition=3`,
   then lower to `2`, `1` and `0`. Each pod flips `/_quorix/ready` to `503` on SIGTERM, waits
   `shutdown.preDrainWaitSeconds`, drains HTTP requests, leaves the cluster, flushes to disk, and
   after restart stays not ready until the open copies assigned to it at join time are open and in
   sync (closed indices, copies blocked by `allocation.enable: none` or `new_primaries`, and
   replicas under `allocation.enable: primaries` are skipped; the
   `quorix.readiness.catch_up_timeout` timer starts before joining, and on expiry the node reports
   ready once joined and logs the pending shards).

### Restore

1. To restore one or more indices into the running cluster:
   `POST /_snapshot/backup/<snapshot>/_restore` with `rename_pattern` / `rename_replacement` (or
   after deleting conflicting indices).
2. To restore after a full cluster loss or rollback to an older version: uninstall the release,
   delete the old `data-*` PVCs so the new nodes start empty, install the target chart version with
   the same `snapshot.existingClaim`, register the `fs` repository pointing at the existing snapshot
   directory, and run `POST /_snapshot/backup/<snapshot>/_restore?wait_for_completion=true`.

### Full volume

When a volume fills past `cluster.routing.allocation.disk.watermark.low` / `high` / `flood_stage`,
stop writes or delete unneeded indices first, and run `POST /<index>/_forcemerge` if 1.0.8 segments
were unpacked during an upgrade to 1.1.0. A node that does not start because its volume is completely full (`No space left on
device`) needs free space on that volume first: grow it, or remove files that do not belong to Quorix; never delete files below
`path.data` by hand. To grow storage:

- **StorageClass with `allowVolumeExpansion: true`:** patch each PVC's
  `spec.resources.requests.storage` to the larger size (for example
  `kubectl -n quorix patch pvc data-quorix-0 -p '{"spec":{"resources":{"requests":{"storage":"200Gi"}}}}'`),
  wait for resizing to finish, then keep `persistence.size` updated for future pods. Because
  StatefulSet `volumeClaimTemplates` is immutable, recreate only the StatefulSet object with
  `kubectl -n quorix delete statefulset quorix --cascade=orphan` before running `helm upgrade` so
  existing pods and PVCs remain intact.
- **StorageClass without expansion:** update `persistence.size` to the larger size first, delete
  only the StatefulSet object with `kubectl -n quorix delete statefulset quorix --cascade=orphan`
  (leaving existing pods and PVCs running), and run `helm upgrade` with
  `cluster.updatePartition` set to `replicaCount` so the StatefulSet is recreated with the larger
  `volumeClaimTemplates` without restarting pods. Then replace one pod at a time: exclude it with
  `cluster.routing.allocation.exclude._name`, wait until `_cat/allocation` shows no copies on it
  and the cluster is `green`, delete the pod (wait for termination) and then its PVC so the
  StatefulSet provisions the new PVC at the larger size, wait for the pod to become Ready, clear
  the exclusion, and wait for `green` before moving to the next pod. Never touch a second pod while
  any copy is missing.

## Security and TLS

Without security, anyone who can reach a node has full access, and the traffic between nodes is encrypted
but its peers are not checked. With security on, nodes must authenticate each other with certificates from
one CA, and a node whose certificate that CA did not sign cannot join. Every node certificate must carry the
name `quorix-transport` as a subject alternative name (set by `transport.tls.server_name`), next to the
names of the node itself. Make the certificates with OpenSSL 1.1.1 or newer:

```bash
mkdir -p docker/certs && cd docker/certs
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -keyout ca.key -out ca.crt \
  -days 3650 -subj "/CN=quorix-ca" -addext "basicConstraints=critical,CA:TRUE" \
  -addext "keyUsage=critical,keyCertSign,cRLSign"
for i in 1 2 3; do
  openssl req -new -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
    -keyout quorix-$i.key -out quorix-$i.csr -subj "/CN=quorix-$i"
  printf "subjectAltName=DNS:quorix-$i,DNS:quorix-transport,DNS:localhost,IP:127.0.0.1\nextendedKeyUsage=serverAuth,clientAuth\nkeyUsage=digitalSignature\n" > ext.cnf
  openssl x509 -req -in quorix-$i.csr -CA ca.crt -CAkey ca.key -CAcreateserial -out quorix-$i.crt \
    -days 825 -extfile ext.cnf
done
chmod 644 *.key && cd ../..    # the container user must be able to read them: for a local trial only
```

Then start the cluster with the second compose file. `QUORIX_ADMIN_PASSWORD` is the password of the user
`admin` (at least 8 characters, three of lower case, upper case, digits and symbols). `docker/certs/` is
ignored by git.

```bash
export QUORIX_ADMIN_PASSWORD='<choose a password>'
docker compose -f docker/compose.cluster.yml -f docker/compose.cluster.security.yml up -d --wait
curl -s --cacert docker/certs/ca.crt -u "admin:$QUORIX_ADMIN_PASSWORD" 'https://localhost:9200/_cluster/health?pretty'
```

For plain processes add `plugins.security.disabled: false`, `http.tls.cert`, `http.tls.key`,
`transport.tls.cert`, `transport.tls.key`, `transport.tls.ca` and `transport.tls.server_name` to each
`quorix.yml`, and start with `QUORIX_INITIAL_ADMIN_PASSWORD` set. The admin user is created by the node that
leads the cluster once it has formed; set `plugins.security.compliance.salt` to the same 16 characters on all
nodes if you use masked fields. For Helm, make one certificate with the extra name `quorix-transport` and
store it with the CA, then:

```bash
kubectl create secret generic quorix-transport-tls --from-file=tls.crt=node.crt --from-file=tls.key=node.key --from-file=ca.crt=ca.crt
helm install quorix deploy/helm/quorix --set replicaCount=3 --set security.enabled=true \
  --set security.tlsSecretName=<http tls secret> --set security.adminPasswordSecret.name=<secret with key password> \
  --set security.transportTlsSecretName=quorix-transport-tls
```

## Key for the credentials of model connectors

The credentials of a connector to a remote model are stored encrypted. A single node makes its own key file
(`ml.keystore`) with the first credential. In a cluster every node needs the same key; without it a connector
with a credential is refused. Make one key and keep a copy in a safe place, because the credentials cannot be
read without it:

```bash
openssl rand -base64 32
```

- Docker Compose: set `QUORIX_ML_MASTER_KEY` in the shell that runs `docker compose`; all three nodes get it.
- Plain processes: set `QUORIX_ML_MASTER_KEY` on every node.
- Helm: `kubectl create secret generic quorix-ml-key --from-literal=key='<the key>'`, then install or upgrade
  with `--set ml.masterKeySecret.name=quorix-ml-key`.

To use another key, change it on all nodes and enter the credentials of the connectors again.

## Check the cluster

```bash
curl -s 'localhost:9200/_cluster/health?pretty'     # status, number_of_nodes
curl -s 'localhost:9200/_cat/nodes?v'               # * marks the cluster manager
curl -s 'localhost:9200/_cat/shards?v'              # where every copy is, and its state
curl -s 'localhost:9200/_cluster/allocation/explain?pretty'   # why a copy is unassigned
```

`green`: every copy is in sync. `yellow`: all primaries work, some copies are missing or recovering. `red`:
an index has no usable copy, or this node has no cluster manager (`discovered_cluster_manager` is `false`).
Wait for a state with `?wait_for_status=green&timeout=120s`.

## Add a node

Start it with the seed hosts of the cluster and a new `node.name`. Compose: copy the `quorix-3` service as
`quorix-4` and add its volume. Kubernetes: `helm upgrade quorix deploy/helm/quorix --set replicaCount=4`
(keep `replicaCount` at 3 or more, and odd if every node should vote). Plain processes: start it with the
same file and another `node.name`.

```bash
curl -s 'localhost:9200/_cat/nodes?v'
```

The node joins the running cluster; `cluster.initial_cluster_manager_nodes` is ignored once a cluster is
found. The new node is a voter, so for five voters add two nodes. A node that should only hold data and
never vote starts with `node.roles: [data, ingest]`. Every data node that joins takes its share: copies move
to it from the fullest nodes, a few at a time (`_cat/shards` shows them as `RELOCATING`, `_cluster/health`
counts them in `relocating_shards`). Nothing has to be changed on the indices.

## Empty a node

`PUT /_cluster/settings {"persistent":{"cluster.routing.allocation.exclude._name":"quorix-3"}}` moves every
copy off the node (`_ip`, `_host`, `_id` and node attributes work too), and `index.routing.allocation.*`
and `cluster.routing.allocation.enable` apply to the placement as in OpenSearch. Cluster-level
`total_shards_per_node` and `total_primary_shards_per_node` count logical shards (`1` per unit on split
indices, `number_of_shards` on an unsplit index); index-level `index.routing.allocation.total_shards_per_node`
and `total_primary_shards_per_node` apply to split indices only. When `_cat/allocation` shows no copy on
the node, stop it. Copies also move on request:
`POST /_cluster/reroute {"commands":[{"move":{"index":"logs","shard":0,"from_node":"quorix-1","to_node":"quorix-3"}}]}`
moves that shard copy for a split index, or the whole index copy for an unsplit index (where the shard
number is ignored); `cancel` with the node of the move stops it. `allocate_replica` places an unassigned
replica on a data node and checks allocation deciders. `allocate_stale_primary` checks that the target node
actually holds data for the shard (including on `dry_run=true`; unreachable targets are refused).
`allocate_stale_primary` and `allocate_empty_primary` require `accept_data_loss: true`, ignore deciders,
raise the primary term, and start a new shard history; returning old copies are discarded only after a
present in-sync peer confirms it has the shard open under the new history. Multiple commands in one reroute
request apply atomically at placement version 4 (on mixed clusters below version 4, `move`/`cancel` batches
run sequentially). These commands require placement version 4 (all nodes on 1.0.7+); once a cluster advances
to placement version 4, a 1.0.6 node (max placement version 3) refuses its snapshots and version-4 deltas,
so it cannot go back to 1.0.6 without restoring from a pre-upgrade snapshot.
A cluster with a single data node keeps its own rules for single shards.

## Remove a node

Stop it, and wait. A stopped node leaves the cluster at once and is gone for good after
`index.unassigned.node_left.delayed_timeout` (one minute by default). Then its copies are built on the
remaining nodes and it stops being a voter, which `GET /_cluster/state/metadata?filter_path=metadata.cluster_coordination.last_committed_config`
shows. The cluster is `yellow` for that minute. Do not stop a second node before the first one is gone from
that list: stopped nodes count as voters until then, so a second one can leave no majority. Kubernetes:
`helm upgrade ... --set replicaCount=3`, and delete the volume claim of the removed pod
(`kubectl delete pvc data-quorix-3`) unless you want the node back; a node that comes back with its old data
joins as before. Compose: `docker compose -f docker/compose.cluster.yml stop quorix-4`, then remove the
service and its volume from the file. A node that is away keeps its place until it is released, and moves
no other copy while it is away; when it returns, it catches up.

A cluster cannot shrink below the number of copies: with 2 replicas it needs 3 nodes to be `green`.

## Replace a dead node

Start a new node with the same `node.name` and an empty data directory. Kubernetes: delete the pod and its
volume claim. Compose: `docker compose -f docker/compose.cluster.yml rm -sf quorix-3`, remove its volume
(`docker volume rm <project>_quorix-3-data`) and run `up -d`. The new node joins at once. While the old
node still counts as absent, which lasts one minute, the copies it held stay missing; then they are built
where they fit, which may be on other nodes than the new one. An index whose copies were all on lost nodes
stays `red` until one of them returns.

## When a shard stays red

If a shard stays `red` after a node failure or full restart because its surviving primary is missing
confirmed operations recorded in `history_floor`, Quorix refuses to activate the behind copy so
sequence numbers are never reused and confirmed writes are never silently overwritten.

1. Check the reason, the required `history_floor`, and which node holds it:

   ```bash
   curl -s 'http://127.0.0.1:9200/_cluster/allocation/explain?pretty' \
     -H 'Content-Type: application/json' \
     -d '{"index":"logs","shard":0,"primary":true}'
   ```

2. Preferred: bring back the node named as `holder` with its original data directory intact. Its
   copy is kept protected from deletion or overwrite until the primary catches up to `history_floor`.
3. Only if that node and its data are gone for good, accept the loss of the missing operations and
   start a new history on a surviving copy:

   ```bash
   curl -s -X POST 'http://127.0.0.1:9200/_cluster/reroute?pretty' \
     -H 'Content-Type: application/json' \
     -d '{"commands":[{"allocate_stale_primary":{"index":"logs","shard":0,"node":"quorix-1","accept_data_loss":true}}]}'
   ```

This works both when the primary is unassigned and when a candidate primary is stuck initializing
below `history_floor`.

## Rolling restart and upgrade

One node at a time: stop it (a stop signal makes it leave properly), start it, wait for `green`, go on.

```bash
curl -s 'localhost:9200/_cluster/health?wait_for_status=green&timeout=120s'
```

The node comes back in a few seconds and its copies catch up from the other copies. Writes to other nodes
keep working. A client that talks to the node that restarts sees refused connections for those seconds, so
let it retry or use several nodes. For an upgrade replace the binary or image before each start: Compose,
`docker compose -f docker/compose.cluster.yml up -d --no-deps quorix-1`, then the next service. Helm: set
`--set cluster.updatePartition=3` together with the new `image.tag`, then lower it to 2, 1 and 0, waiting for
`green` after each step; with the default `0` Kubernetes goes on as soon as a pod has joined.

A node never gets index files from a node of a newer version. If a node that still runs the old version crashes or
gets a new copy during the upgrade, that copy waits and the cluster stays `yellow`. `_cat/shards` then shows only
replicas on nodes with the old version as not started: go on and upgrade one of these nodes next.

### Resize ownership and placement version 5

Since 1.2.1, `_shrink`, `_split`, and `_clone` record their owner node and process id in the cluster state so a
stopped or restarted node's unfinished target is removed automatically. The first resize raises the cluster to placement
version 5 once every Raft member (including absent ones) supports it; after that, a `1.1.2` node can no longer join or
replay the log. Without running a resize, rollback to `1.1.2` stays possible. Before
you go back, let running snapshots of snapshot management policies finish; `1.1.2` does not know their stored `pending_name`.

Finish upgrading every node before running a resize: a new node refuses `_shrink`, `_split`, or `_clone` with HTTP
`503` naming any member still below placement version 5 (instead of falling back to untracked creation). A member that
is gone for good is removed from the cluster after `index.unassigned.node_left.delayed_timeout`; if it holds the only
copy of an index, restart it on the new version or delete that index. A resize started through a node that still runs
`1.1.2` keeps the old behavior without owner tracking.

### From 1.0.8

Take a snapshot, because there is no other way back. Then upgrade node by node as above.

Keep disk space free: segments that 1.0.8 wrote hold some parts compressed as one piece, and 1.1.0 unpacks them once into
files beside the segment when a search needs them. For 15 GB of JSON the data directory grew from 11.8 to 17.3 GB. The space
comes back when the segments are merged, for example by `POST /<index>/_forcemerge`.

Until every node runs 1.1.0 (a stopped node counts until it is removed from the cluster), segments are written in the form
that 1.0.8 can read, and what 1.0.8 cannot read is refused with an error: the analyzers `bert-uncased` and `mbert-uncased` in
mappings, and `neural_sparse` with `analyzer` in the filter of an alias. A single node writes the new form at once.

### Back to 1.0.8

Only by restoring the snapshot that was taken before the upgrade, into an empty data directory. 1.0.8 does not start
with segments that 1.1.0 has written (`unsupported format_version 4`); it leaves the files as they are, so 1.1.0 can be
started again.

### From 1.0.7

Upgrade node by node as above. Until every node runs 1.0.8 or newer (a stopped node counts until it is removed from the
cluster), what 1.0.7 cannot read is refused with an error:

- search pipelines with `rerank` and `by_field`, with an empty `ml_opensearch.model_id`, with the normalization
  technique `rrf`, or with `z_score` and `lower_bounds` that are not numbers;
- connectors with a credential.

### Back to 1.0.7

A cluster with 1.0.8 can go back to 1.0.7 without a snapshot. Take one anyway before you start.

1. Delete the search pipelines of the kinds above. 1.0.7 does not start while one of them exists; its log then names
   the pipeline (`replicated search pipeline [<id>] is corrupt`).

   ```bash
   curl -s 'localhost:9200/_search/pipeline?pretty'
   curl -XDELETE 'localhost:9200/_search/pipeline/<id>'
   ```

2. Change the version node by node. A node with 1.0.7 does not take index files from a node with 1.0.8, so its copies
   wait and the cluster stays `yellow` until the last node is back. Until then an index can have a single usable copy:
   do not stop a second node, and expect a short break of reads and writes while the last node restarts.
3. Wait for `green`.

What is different on 1.0.7 afterwards:

- Connectors with a credential are kept, but remote models cannot be called. Do not change a credential on 1.0.7; enter
  the credentials again after the next upgrade.
- `rank_constant` of the `score-ranker-processor` (always `60`), and `mode` and `upper_bounds` of `min_max` are ignored.
- Chunks of a `semantic` field without a `token_limit` hold 100 tokens instead of 384.

From 1.0.8 on, a node starts although it cannot read a search pipeline, stored script, k-NN model, data source, snapshot
repository or policy of a newer version. It writes a warning, keeps the definition, and only its use is an error.
Security definitions have to be readable.

### From 1.0.3 or older

Upgrade node by node as above. While such a node is in the cluster, copies are placed as 1.0.3 places them, and
a newer node does nothing that the old node would not understand. Use nothing new until every node is upgraded:
a setting or mapping parameter that the old version does not know is dropped by the old nodes.

Once every node the cluster knows runs 1.0.4 or newer, the cluster switches by itself (`placement_version_set`
in the log) and spreads the copies over the nodes, a few at a time. **There is no way back to 1.0.3 after that.**
A node of 1.0.3 or older is refused, and it does not start on a data directory that was written after the switch.
To be able to return, take a snapshot before the upgrade.

A node that is down counts too. The cluster forgets it after
`index.unassigned.node_left.delayed_timeout` and then switches. It cannot forget a node that holds the only
copy of an index: start that node again with the new version, or delete the index.

### Split indices and placement version 2

In 1.0.6, new indices (and data stream backing indices) with `number_of_shards > 1` are created with one
engine per shard and spread over the data nodes. Existing indices created before 1.0.6 keep their single-unit
layout until you convert them in place:

```bash
curl -XPOST 'localhost:9200/{index}/_convert_shards?wait_for_completion=true'
```

During a rolling upgrade from 1.0.5 or older, nothing is split and `_convert_shards` is refused while any
known node (including a down node, until forgotten after `index.unassigned.node_left.delayed_timeout`) still
reports an older placement version. Once every known node runs 1.0.6 or newer, the cluster switches to
placement version 3 automatically (`placement_version_set` in the log); split indices need version 2, restores
that keep the primary term of their shards need version 3. **There is no way back to 1.0.5 or
older after that switch**: older binaries are refused when joining and will not start on cluster state or
snapshots written after the switch. Take a snapshot before upgrading. A converted index can only return to
a single-unit layout by reindexing, shrinking, or restoring a snapshot taken before conversion.

**Standalone nodes:** Without a cluster, 1.0.6 splits new indices and data streams with `number_of_shards > 1`
immediately. Once one has been created, 1.0.5 refuses to start on that data directory because it cannot read
the metadata log entry; take a snapshot first if you may need to go back. Existing unsplit indices on a
standalone node cannot be converted with `_convert_shards` (reindex or restore instead). When a standalone
node with split indices later founds a cluster, takeover waits until the cluster reaches placement version 2.
Data streams grow with the node too: their generation, timestamp field, template, and backing indices move
over in order, without reindexing.

**Interrupted resize operations:** If `_split`, `_shrink`, or `_clone` is interrupted before it finishes
(for example, the coordinating node stops or crashes), the target index stays blocked for reads and writes.
Delete the target index (`DELETE /{target}`) and run the operation again.

## Backup

Use the snapshot API. A repository of type `fs` is a directory that every node can write to under the same
path, for example a network volume; name its parent in `path.repo` of every node. The user that runs Quorix must
be allowed to write there: in the image that is uid 65532, so `chown 65532:65532` the directory once.

Helm: create a volume claim with the access mode `ReadWriteMany` and name it; every pod mounts it and has it in
`path.repo`. The pods restart one by one. Shares that ignore `fsGroup`, often NFS, need the `chown` too. The
location in the example below is then `/var/lib/quorix/snapshots/quorix`.

```bash
helm upgrade quorix deploy/helm/quorix --reset-then-reuse-values --set snapshot.existingClaim=quorix-snapshots
```

```bash
curl -XPUT localhost:9200/_snapshot/backup -H 'content-type: application/json' \
  -d '{"type":"fs","settings":{"location":"/mnt/backup/quorix"}}'
curl -XPUT 'localhost:9200/_snapshot/backup/first?wait_for_completion=true'
curl -XPOST localhost:9200/_snapshot/backup/first/_restore -H 'content-type: application/json' \
  -d '{"indices":"books","rename_pattern":"(.+)","rename_replacement":"restored-$1"}'
```

`_snapshot/backup/_verify` checks the node that answers, not the others, so ask each node once.

Snapshots are incremental: segments that a former snapshot holds are not copied again. Snapshot policies
(`_plugins/_sm/policies`) take and delete them on a schedule.

Without a shared directory copy the data to a second Quorix instance with the migration tool, which also
works the other way round to restore:

```bash
quorix migrate clone-meta --from http://localhost:9200 --to http://backup:9200 --indices books,logs
quorix migrate reindex    --source http://localhost:9200 --target http://backup:9200 --indices books,logs
```

Index names are listed one by one (no wildcards). Add `--user`/`--source-user` and `--ca-cert` for a
cluster with security. Copying the data directory of a running node does not give a consistent backup, and
a copy of one node's directory does not start as a node of another cluster.

## When nodes fail

| What fails | What happens |
| --- | --- |
| One node of three | Failure is noticed within seconds (refused connection) or after about 30 seconds (silent node). Reads continue. Writes to shards (or unsplit indices) whose primary was on the node wait until another copy is promoted, usually a few seconds, up to about half a minute, then continue. The cluster is `yellow`. After one minute its shard copies (or whole copies for unsplit indices) are built on another node, if there is one. If it returns earlier, it catches up. |
| The cluster manager | Another node is elected; metadata changes and writes wait until then, which can take several seconds. |
| Two of three | No majority: no cluster manager. Writes, index creation and every other state change answer `503` after waiting 30 to 60 seconds. Reads continue on the surviving node for shards or unsplit indices it holds a copy of (all of them only with 2 replicas). `discovered_cluster_manager` is `false`. When one of the two returns, the cluster works again with no data lost. |
| All three | Start them in any order with their old data and settings. The cluster forms when a majority is up. |
| A node that stops answering but is not dead | Treated like a failed node; it rejoins when it answers again and its stale copy is rebuilt from the others. |

## Limits

- New multi-shard indices are split across nodes (one engine per shard); existing indices from before 1.0.6
  stay unsplit until `POST /{index}/_convert_shards` is called in a cluster at placement version 2.
- Copies are spread by unit count (one per shard for split indices, one per index for unsplit indices), so a
  node that joins takes its share of the cluster.
- If `_split`, `_shrink`, or `_clone` is interrupted before it finishes, the target index stays blocked for
  reads and writes; delete it and run the operation again.
- Up to the number of copies minus one nodes may fail without losing a shard; a majority of voters must
  stay up for writes and changes.
- Query data source credentials are kept in the cluster state in clear text.
