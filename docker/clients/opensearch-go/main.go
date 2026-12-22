package main

import (
	"context"
	"crypto/tls"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"strings"

	"github.com/opensearch-project/opensearch-go/v4"
	"github.com/opensearch-project/opensearch-go/v4/opensearchapi"
)

func envOr(k, fallback string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return fallback
}

func main() {
	url := envOr("QUORIX_URL", "https://quorix:9200")
	user := envOr("QUORIX_USER", "admin")
	pass := envOr("QUORIX_PASSWORD", "QuorixTest!123")

	client, err := opensearchapi.NewClient(opensearchapi.Config{
		Client: opensearch.Config{
			Addresses: []string{url},
			Username:  user,
			Password:  pass,
			Transport: &http.Transport{
				TLSClientConfig: &tls.Config{InsecureSkipVerify: true},
			},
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
	if info.Version.Distribution != "opensearch" || info.Version.Number != "3.10.1" {
		panic(fmt.Sprintf("unexpected version: %+v", info.Version))
	}

	bulkBody := strings.Join([]string{
		`{"index":{"_index":"ci-client-go","_id":"1"}}`,
		`{"service":"api","latency_ms":18}`,
		`{"create":{"_index":"ci-client-go","_id":"2"}}`,
		`{"service":"web","latency_ms":32}`,
		"",
	}, "\n")
	bulkResp, err := client.Bulk(ctx, opensearchapi.BulkReq{
		Body:   strings.NewReader(bulkBody),
		Params: opensearchapi.BulkParams{Refresh: "true"},
	})
	if err != nil || bulkResp.Errors {
		panic(fmt.Sprintf("bulk failed: err=%v resp=%+v", err, bulkResp))
	}

	searchResp, err := client.Search(ctx, &opensearchapi.SearchReq{
		Indices: []string{"ci-client-go"},
		Body:    strings.NewReader(`{"query":{"match_all":{}}}`),
	})
	if err != nil || searchResp.Hits.Total.Value < 2 {
		b, _ := json.Marshal(searchResp)
		panic(fmt.Sprintf("search failed: err=%v resp=%s", err, string(b)))
	}

	fmt.Println("opensearch-go E2E PASSED")
}
