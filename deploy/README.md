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
  node shows the same, and the next cluster manager continues where the last one stopped.
- **The default is one replica**, so a single node shows `yellow`: the second copy has no node. With three
  nodes it is `green`.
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
`ghcr.io/emresimseeek/quorix:1.1.0`; to use another one, set `QUORIX_IMAGE`.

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
helm install quorix oci://ghcr.io/emresimseeek/charts/quorix --version 1.1.0 --set replicaCount=3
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
- a readiness probe that passes once the node has found its cluster manager, and a liveness probe that only
  asks whether the node answers, so a node that waits for a majority is taken out of the service but not
  restarted;
- a 60 second grace period, in which the node tells the cluster that it leaves.

Readiness means "joined", not "green": after a restart the node is ready before its copies are rebuilt.
Every pod is a voter; use 3 or 5. A single-node release can be raised to three, and the first pod keeps its
data. Kubernetes does not restart that pod by itself: the new pods are not ready before they have found it,
and it does not listen for them before it is restarted. So delete it once after the upgrade:

```bash
helm upgrade quorix deploy/helm/quorix --reuse-values --set replicaCount=3
kubectl delete pod quorix-0
kubectl rollout status statefulset/quorix
```

Render and check the chart with `sh deploy/helm/check.sh` (needs only Docker).
`bash deploy/helm/test-k8s.sh` installs it on a throwaway Kubernetes cluster in Docker.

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
