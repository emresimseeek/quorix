# Security

This page shows how to enable TLS and authentication, create users and roles, and enforce document-level security (DLS), field-level security (FLS), and field masking in Quorix 1.3.

## Generate a CA and server certificate

Create an EC CA and a server certificate valid for `localhost` and `127.0.0.1`. Keep `ca.key` and `node.key` at mode `600`. The image runs as user `65532:65532`: on Linux, run `chown 65532:65532 certs/node.key` (or mount the key as a Docker secret with `uid: "65532"` and `mode: 0400`). For a cluster, add `DNS:quorix-transport` to `subjectAltName` and see [deploy/README.md](../deploy/README.md#security-and-tls).

```bash
mkdir -p certs && cd certs
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
  -keyout ca.key -out ca.crt -days 365 \
  -subj "/CN=quorix-ca" \
  -addext "basicConstraints=critical,CA:TRUE" \
  -addext "keyUsage=critical,keyCertSign,cRLSign"
openssl req -new -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
  -keyout node.key -out node.csr -subj "/CN=localhost"
printf "subjectAltName=DNS:localhost,IP:127.0.0.1\nextendedKeyUsage=serverAuth,clientAuth\nkeyUsage=digitalSignature\n" > ext.cnf
openssl x509 -req -in node.csr -CA ca.crt -CAkey ca.key -CAcreateserial \
  -out node.crt -days 365 -extfile ext.cnf
chmod 600 ca.key node.key
chmod 644 node.crt ca.crt
cd ..
```

## Start Quorix with security and TLS enabled

Always write the security choice explicitly: set `plugins.security.disabled=false`, mount the certificates, and set `QUORIX_INITIAL_ADMIN_PASSWORD` (at least 8 characters with three of lowercase, uppercase, digits, and symbols) to create the `admin` user.

```bash
export QUORIX_ADMIN_PASSWORD='ChangeMe!2026'
docker run -d --name quorix-sec \
  -p 127.0.0.1:9200:9200 \
  -v "$PWD/certs:/etc/quorix/certs:ro" \
  -v quorix-sec-data:/var/lib/quorix/data \
  -e plugins.security.disabled=false \
  -e http.tls.cert=/etc/quorix/certs/node.crt \
  -e http.tls.key=/etc/quorix/certs/node.key \
  -e QUORIX_INITIAL_ADMIN_PASSWORD="$QUORIX_ADMIN_PASSWORD" \
  ghcr.io/emresimseeek/quorix:1.3 \
  -E network.host=0.0.0.0 \
  -E path.data=/var/lib/quorix/data
```

## Verify authentication is required

Send a request without credentials; Quorix rejects it with HTTP `401`.

```bash
curl -s -o /dev/null -w '%{http_code}' --cacert certs/ca.crt 'https://127.0.0.1:9200/'
```

## Verify the admin account

Authenticate with `admin` and the initial password against the account endpoint.

```bash
curl -s --cacert certs/ca.crt -u "admin:$QUORIX_ADMIN_PASSWORD" \
  'https://127.0.0.1:9200/_plugins/_security/api/account'
```

Response:

```json
{
  "user_name": "admin"
}
```

## Create sample documents

Create a `records` index with two documents belonging to different teams.

```bash
curl -s --cacert certs/ca.crt -u "admin:$QUORIX_ADMIN_PASSWORD" \
  -X PUT 'https://127.0.0.1:9200/records' \
  -H 'Content-Type: application/json' \
  -d '{
    "settings": {"number_of_shards": 1, "number_of_replicas": 0},
    "mappings": {
      "properties": {
        "team": {"type": "keyword"},
        "note": {"type": "text"},
        "email": {"type": "keyword"},
        "secret": {"type": "keyword"}
      }
    }
  }'
```

Response:

```json
{
  "acknowledged": true
}
```

Index one record for team `alpha` and one for team `beta`.

```bash
curl -s --cacert certs/ca.crt -u "admin:$QUORIX_ADMIN_PASSWORD" \
  -X POST 'https://127.0.0.1:9200/_bulk?refresh=true' \
  -H 'Content-Type: application/x-ndjson' \
  --data-binary $'{"index":{"_index":"records","_id":"1"}}\n{"team":"alpha","note":"Alpha report","email":"a@example.com","secret":"top-secret-a"}\n{"index":{"_index":"records","_id":"2"}}\n{"team":"beta","note":"Beta report","email":"b@example.com","secret":"top-secret-b"}\n'
```

Response:

```json
{
  "errors": false
}
```

## Create an internal user

Create a user named `analyst` with a strong password.

```bash
curl -s --cacert certs/ca.crt -u "admin:$QUORIX_ADMIN_PASSWORD" \
  -X PUT 'https://127.0.0.1:9200/_plugins/_security/api/internalusers/analyst' \
  -H 'Content-Type: application/json' \
  -d '{"password": "Analyst!2026"}'
```

Response:

```json
{
  "status": "CREATED"
}
```

## Create a role with DLS, FLS, and masking

Create `alpha_reader` so it can only read documents where `team` is `alpha`, cannot see the `secret` field (`~secret`), and receives a masked hash for `email`.

```bash
curl -s --cacert certs/ca.crt -u "admin:$QUORIX_ADMIN_PASSWORD" \
  -X PUT 'https://127.0.0.1:9200/_plugins/_security/api/roles/alpha_reader' \
  -H 'Content-Type: application/json' \
  -d '{
    "cluster_permissions": [],
    "index_permissions": [
      {
        "index_patterns": ["records"],
        "allowed_actions": ["read"],
        "dls": "{\"term\":{\"team\":\"alpha\"}}",
        "fls": ["~secret"],
        "masked_fields": ["email"]
      }
    ]
  }'
```

Response:

```json
{
  "status": "CREATED"
}
```

Set `plugins.security.compliance.salt` to the same 16 characters on every node in a cluster so masked values match across nodes.

## Map the user to the role

Assign `alpha_reader` to the `analyst` user.

```bash
curl -s --cacert certs/ca.crt -u "admin:$QUORIX_ADMIN_PASSWORD" \
  -X PUT 'https://127.0.0.1:9200/_plugins/_security/api/rolesmapping/alpha_reader' \
  -H 'Content-Type: application/json' \
  -d '{"users": ["analyst"]}'
```

Response:

```json
{
  "status": "CREATED"
}
```

## Search as the restricted user

Verify that `analyst` sees only the `alpha` document without the `secret` field, and that `email` is replaced by a hash.

```bash
curl -s --cacert certs/ca.crt -u 'analyst:Analyst!2026' \
  -X POST 'https://127.0.0.1:9200/records/_search' \
  -H 'Content-Type: application/json' \
  -d '{"query": {"match_all": {}}}'
```

Response:

```json
{
  "hits": {
    "total": {"value": 1, "relation": "eq"},
    "hits": [
      {
        "_id": "1",
        "_source": {
          "team": "alpha",
          "note": "Alpha report"
        }
      }
    ]
  }
}
```

## Verify forbidden actions return 403

Try to delete the `records` index as `analyst`; Quorix denies the request with HTTP `403`.

```bash
curl -s --cacert certs/ca.crt -u 'analyst:Analyst!2026' \
  -X DELETE 'https://127.0.0.1:9200/records'
```

Response:

```json
{
  "status": 403,
  "error": {
    "type": "security_exception"
  }
}
```

## Stop and remove the container

Stop and remove the container while keeping the volume.

```bash
docker rm -f quorix-sec
```
