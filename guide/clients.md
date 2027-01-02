# Official OpenSearch Clients

Quorix 1.3 implements the OpenSearch 3.10.1 REST API (`Lucene 10.6.0`). Use the official OpenSearch client libraries below, not Elasticsearch clients.

Each snippet connects to a local node started with `plugins.security.disabled=true` on `http://127.0.0.1:9200`. For TLS and authentication, pass `https://`, your credentials, and your CA certificate (see [Security](security.md)).

## Python (opensearch-py 3.2.0)

Install the official client:

```bash
pip install opensearch-py==3.2.0
```

Connect, index a document, and search:

```python
from opensearchpy import OpenSearch

client = OpenSearch(hosts=["http://127.0.0.1:9200"])
print(client.info()["version"]["number"])

client.index(index="books", id="1", body={"title": "Rust search"}, refresh=True)
res = client.search(index="books", body={"query": {"match": {"title": "rust"}}})
print(res["hits"]["total"]["value"])
```

Output:

```text
3.10.1
1
```

## JavaScript (@opensearch-project/opensearch 3.10.0)

Install the official client:

```bash
npm install @opensearch-project/opensearch@3.10.0
```

Connect, index a document, and search:

```javascript
import { Client } from "@opensearch-project/opensearch";

const client = new Client({ node: "http://127.0.0.1:9200" });
const info = await client.info();
console.log(info.body.version.number);

await client.index({
  index: "books",
  id: "1",
  body: { title: "Rust search" },
  refresh: true,
});
const res = await client.search({
  index: "books",
  body: { query: { match: { title: "rust" } } },
});
console.log(res.body.hits.total.value);
```

Output:

```text
3.10.1
1
```

## Go (opensearch-go/v4 v4.8.3)

Add the module dependency:

```bash
go get github.com/opensearch-project/opensearch-go/v4@v4.8.3
```

Connect, index a document, and search:

```go
package main

import (
	"context"
	"fmt"
	"strings"

	"github.com/opensearch-project/opensearch-go/v4"
	"github.com/opensearch-project/opensearch-go/v4/opensearchapi"
)

func main() {
	client, err := opensearchapi.NewClient(opensearchapi.Config{
		Client: opensearch.Config{
			Addresses: []string{"http://127.0.0.1:9200"},
		},
	})
	if err != nil {
		panic(err)
	}
	ctx := context.Background()
	info, err := client.Info(ctx, nil)
	if err != nil {
		panic(err)
	}
	fmt.Println(info.Version.Number)

	_, err = client.Index(ctx, opensearchapi.IndexReq{
		Index:      "books",
		DocumentID: "1",
		Body:       strings.NewReader(`{"title":"Rust search"}`),
		Params:     opensearchapi.IndexParams{Refresh: "true"},
	})
	if err != nil {
		panic(err)
	}
	res, err := client.Search(ctx, &opensearchapi.SearchReq{
		Indices: []string{"books"},
		Body:    strings.NewReader(`{"query":{"match":{"title":"rust"}}}`),
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(res.Hits.Total.Value)
}
```

Output:

```text
3.10.1
1
```

## Rust (opensearch 3.0.0)

Add the dependencies in `Cargo.toml` (on minimal Linux images, install `pkg-config` and `libssl-dev` for the default TLS backend):

```toml
[dependencies]
opensearch = "3.0.0"
serde_json = "1"
tokio = { version = "1", features = ["full"] }
url = "2"
```

Connect, index a document, and search:

```rust
use opensearch::http::transport::Transport;
use opensearch::{IndexParts, OpenSearch, SearchParts};
use serde_json::{Value, json};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let transport = Transport::single_node("http://127.0.0.1:9200")?;
    let client = OpenSearch::new(transport);

    let info: Value = client.info().send().await?.json().await?;
    println!("{}", info["version"]["number"].as_str().unwrap());

    client
        .index(IndexParts::IndexId("books", "1"))
        .refresh(opensearch::params::Refresh::True)
        .body(json!({ "title": "Rust search" }))
        .send()
        .await?;

    let res: Value = client
        .search(SearchParts::Index(&["books"]))
        .body(json!({ "query": { "match": { "title": "rust" } } }))
        .send()
        .await?
        .json()
        .await?;
    println!("{}", res["hits"]["total"]["value"]);
    Ok(())
}
```

Output:

```text
3.10.1
1
```

## Java (opensearch-java 3.9.0)

Add the dependencies (Gradle Kotlin DSL):

```kotlin
dependencies {
    implementation("org.opensearch.client:opensearch-java:3.9.0")
    implementation("org.apache.httpcomponents.client5:httpclient5:5.4.1")
    implementation("com.fasterxml.jackson.core:jackson-databind:2.18.2")
}
```

Connect, index a document, and search:

```java
import java.util.Map;
import org.apache.hc.core5.http.HttpHost;
import org.opensearch.client.json.jackson.JacksonJsonpMapper;
import org.opensearch.client.opensearch.OpenSearchClient;
import org.opensearch.client.opensearch._types.Refresh;
import org.opensearch.client.transport.httpclient5.ApacheHttpClient5TransportBuilder;

public final class Main {
    public static void main(String[] args) throws Exception {
        HttpHost host = new HttpHost("http", "127.0.0.1", 9200);
        var transport = ApacheHttpClient5TransportBuilder.builder(host)
            .setMapper(new JacksonJsonpMapper())
            .build();
        OpenSearchClient client = new OpenSearchClient(transport);

        System.out.println(client.info().version().number());
        client.index(i -> i
            .index("books")
            .id("1")
            .document(Map.of("title", "Rust search"))
            .refresh(Refresh.True));
        var res = client.search(
            s -> s.index("books").query(q -> q.match(m -> m.field("title").query(v -> v.stringValue("rust")))),
            Map.class);
        System.out.println(res.hits().total().value());
        transport.close();
    }
}
```

Output:

```text
3.10.1
1
```
