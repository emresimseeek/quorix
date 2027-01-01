#!/bin/bash
# Writes the snapshot repositories of this directory with real nodes of OpenSearch, and beside each
# the documents the node itself returns: `bash make.sh` with Docker. The documents are made up.
set -euo pipefail
cd "$(dirname "$0")"
port=39298

write() {
  local version=$1 out=$2 name="quorix-testdata-$$"
  docker run -d --rm --name "$name" --cpus 2 --memory 2g -p "127.0.0.1:$port:9200" \
    -e discovery.type=single-node -e DISABLE_SECURITY_PLUGIN=true \
    -e OPENSEARCH_JAVA_OPTS="-Xms1g -Xmx1g" -e path.repo=/tmp/repo \
    "opensearchproject/opensearch:$version" >/dev/null
  trap 'docker rm -f "$name" >/dev/null 2>&1' RETURN
  for _ in $(seq 120); do curl -sf -o /dev/null "http://127.0.0.1:$port" && break; sleep 2; done

  req() { curl -sSf -m 60 -H 'content-type: application/json' -X "$1" "http://127.0.0.1:$port$2" ${3:+--data-binary "$3"} >/dev/null; }
  bulk() { curl -sSf -m 60 -H 'content-type: application/x-ndjson' -X POST "http://127.0.0.1:$port/_bulk?refresh=true" --data-binary @- >/dev/null; }
  doc() { printf '{"title":"item %s of %s","n":%s,"tags":["a","b%s"],"body":"%s"}' "$1" "$2" "$1" $(($1 % 7)) "$(printf 'the quick brown fox %.0s' $(seq $(($1 % 5 + 1))))"; }
  docs() { # index from to [routing]
    for i in $(seq "$2" "$3"); do
      printf '{"index":{"_index":"%s","_id":"%s"%s}}\n%s\n' "$1" "$i" "${4:+,\"routing\":\"r$((i % 3))\"}" "$(doc "$i" "$1")"
    done | bulk
  }
  index() { # name shards settings
    req PUT "/$1" "{\"settings\":{\"number_of_shards\":$2,\"number_of_replicas\":0${3:+,$3}},\"mappings\":{\"properties\":{\"n\":{\"type\":\"integer\"},\"title\":{\"type\":\"text\"}}}}"
  }

  index plain 1
  index routed 2
  index best 1 '"index.codec":"best_compression"'
  index zstd 1 '"index.codec":"zstd"'
  index nodict 1 '"index.codec":"zstd_no_dict"'
  index merged 1 '"index.merge.policy.deletes_pct_allowed":50'
  req PUT /nosource '{"settings":{"number_of_replicas":0},"mappings":{"_source":{"enabled":false}}}'
  req PUT /nosource/_doc/1 '{"a":1}'
  docs plain 1 40
  docs routed 1 40 routing
  for i in best zstd nodict; do docs "$i" 1 300; done
  docs merged 1 30
  req POST /_flush
  # Deletes and updates of documents that a flushed segment holds, and ids of every shape.
  req DELETE /plain/_doc/3
  req PUT /plain/_doc/4 '{"title":"updated","n":400}'
  req POST '/plain/_update/5' '{"doc":{"n":500}}'
  req DELETE '/routed/_doc/7?routing=r1'
  req PUT /plain/_doc/007 '{"title":"leading zeros"}'
  req PUT /plain/_doc/a-b_c '{"title":"base64 like"}'
  req PUT '/plain/_doc/%C3%BCml%20%C3%A4' '{"title":"not ascii"}'
  req POST /plain/_doc '{"title":"an id of the node"}'
  docs merged 31 60
  req DELETE /merged/_doc/2
  req DELETE /merged/_doc/33
  req POST '/merged/_forcemerge?max_num_segments=1'
  docs merged 61 70
  req DELETE /merged/_doc/65
  # Pipelines that change a document each time they run, and a block.
  req PUT /_ingest/pipeline/stamp '{"processors":[{"set":{"field":"stamped","value":"once"}}]}'
  req PUT /_ingest/pipeline/tally '{"processors":[{"append":{"field":"tally","value":"x"}}]}'
  index piped 1 '"index.default_pipeline":"stamp","index.final_pipeline":"tally"'
  docs piped 1 5
  req PUT /piped/_alias/piped-alias
  req POST /_flush
  req PUT /piped/_settings '{"index.blocks.write":true}'
  req PUT /plain/_alias/plain-alias
  req PUT /_snapshot/r '{"type":"fs","settings":{"location":"/tmp/repo/r"}}'
  req PUT '/_snapshot/r/first?wait_for_completion=true' '{"indices":"plain","include_global_state":false}'
  # A second, incremental snapshot shares files with the first.
  docs plain 41 45
  req DELETE /plain/_doc/10
  req POST /_flush
  req PUT '/_snapshot/r/s1?wait_for_completion=true' '{"indices":"*,-.*"}'
  req POST /_refresh

  rm -rf "$out"
  mkdir -p "$out/expected"
  docker cp "$name:/tmp/repo/r" "$out/repo"
  for i in plain routed best zstd nodict merged piped; do
    curl -sSf -m 60 "http://127.0.0.1:$port/$i/_search?size=1000&sort=_doc" |
      python3 -c 'import json,sys
for h in sorted(json.load(sys.stdin)["hits"]["hits"], key=lambda h: h["_id"]):
    print(json.dumps({k: h[k] for k in ("_id", "_routing", "_source") if k in h}, ensure_ascii=False, sort_keys=True))' \
        >"$out/expected/$i.ndjson"
  done
}

write 2.19.6 v2
write 3.10.1 v3
du -sh v2 v3
