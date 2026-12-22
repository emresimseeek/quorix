package quorix;

import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.net.URI;
import java.util.Map;
import javax.net.ssl.SSLContext;
import org.apache.hc.client5.http.auth.AuthScope;
import org.apache.hc.client5.http.auth.UsernamePasswordCredentials;
import org.apache.hc.client5.http.impl.auth.BasicCredentialsProvider;
import org.apache.hc.client5.http.impl.nio.PoolingAsyncClientConnectionManagerBuilder;
import org.apache.hc.client5.http.ssl.ClientTlsStrategyBuilder;
import org.apache.hc.client5.http.ssl.NoopHostnameVerifier;
import org.apache.hc.core5.http.HttpHost;
import org.apache.hc.core5.ssl.SSLContextBuilder;
import org.opensearch.client.json.jackson.JacksonJsonpMapper;
import org.opensearch.client.opensearch.OpenSearchClient;
import org.opensearch.client.opensearch.core.BulkRequest;
import org.opensearch.client.opensearch.core.SearchResponse;
import org.opensearch.client.opensearch.core.bulk.BulkOperation;
import org.opensearch.client.transport.httpclient5.ApacheHttpClient5TransportBuilder;

public final class Verify {
    public static void main(String[] args) throws Exception {
        String rawUrl = System.getenv().getOrDefault("QUORIX_URL", "https://quorix:9200");
        String user = System.getenv().getOrDefault("QUORIX_USER", "admin");
        String pass = System.getenv().getOrDefault("QUORIX_PASSWORD", "QuorixTest!123");

        URI uri = URI.create(rawUrl);
        HttpHost host = new HttpHost(uri.getScheme(), uri.getHost(), uri.getPort());

        BasicCredentialsProvider creds = new BasicCredentialsProvider();
        creds.setCredentials(
            new AuthScope(host),
            new UsernamePasswordCredentials(user, pass.toCharArray())
        );

        SSLContext sslContext = SSLContextBuilder.create()
            .loadTrustMaterial(null, (chain, authType) -> true)
            .build();

        // Enforce strict Jackson unknown-property checking.
        ObjectMapper strictMapper = new ObjectMapper()
            .configure(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, true);

        var transport = ApacheHttpClient5TransportBuilder.builder(host)
            .setMapper(new JacksonJsonpMapper(strictMapper))
            .setHttpClientConfigCallback(http -> http
                .setDefaultCredentialsProvider(creds)
                .setConnectionManager(
                    PoolingAsyncClientConnectionManagerBuilder.create()
                        .setTlsStrategy(
                            ClientTlsStrategyBuilder.create()
                                .setSslContext(sslContext)
                                .setHostnameVerifier(NoopHostnameVerifier.INSTANCE)
                                .build()
                        )
                        .build()
                ))
            .build();

        OpenSearchClient client = new OpenSearchClient(transport);
        var info = client.info();
        if (!"3.10.1".equals(info.version().number())) {
            throw new IllegalStateException("Expected 3.10.1, got " + info.version().number());
        }
        if (!"10.6.0".equals(info.version().luceneVersion())) {
            throw new IllegalStateException(
                "Expected Lucene 10.6.0, got " + info.version().luceneVersion()
            );
        }

        BulkRequest bulk = BulkRequest.of(b -> b
            .index("ci-client-java")
            .operations(BulkOperation.of(op -> op
                .index(idx -> idx.id("1").document(Map.of("service", "api", "latency_ms", 22)))))
        );
        var bulkResp = client.bulk(bulk);
        if (bulkResp.errors()) {
            throw new IllegalStateException("Bulk reported errors");
        }

        SearchResponse<Map> search = client.search(
            s -> s.index("ci-client-java").query(q -> q.matchAll(m -> m)),
            Map.class
        );
        if (search.hits().total() == null || search.hits().total().value() < 1) {
            throw new IllegalStateException("Expected at least 1 hit");
        }

        transport.close();
        System.out.println("opensearch-java E2E PASSED");
    }
}
