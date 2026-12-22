//! OpenSearch Benchmark (`OSB`) deterministic synthetic workloads:
//! - `nyc_taxis` (`1,000` taxi trips: temporal, numeric, keyword, `geo_point`)
//! - `http_logs` (`1,000` HTTP access logs: `@timestamp`, `ip`, `text`, `status`, `size`, `method`)
//!
//! Includes independent in-memory Rust oracle computations for exact hit and bucket parity checks.

use std::collections::BTreeMap;

/// Number of deterministic records generated for each OSB dataset.
pub const DEFAULT_OSB_DOC_COUNT: usize = 200;

/// Single synthetic `nyc_taxis` document.
#[derive(Debug, Clone)]
pub struct TaxiTrip {
    pub id: usize,
    pub pickup_datetime: String,
    pub dropoff_datetime: String,
    pub passenger_count: i64,
    pub trip_distance: f64,
    pub fare_amount: f64,
    pub tip_amount: f64,
    pub total_amount: f64,
    pub payment_type: &'static str,
    pub cab_color: &'static str,
    pub pickup_lat: f64,
    pub pickup_lon: f64,
}

/// Independent oracle expectations for `nyc_taxis`.
#[derive(Debug, Clone)]
pub struct TaxiOracle {
    pub total_docs: u64,
    pub high_total_count: u64,
    pub max_tip: f64,
    pub fare_sum: f64,
    pub payment_counts: BTreeMap<&'static str, u64>,
    pub cab_counts: BTreeMap<&'static str, u64>,
    pub near_midtown_count: u64,
}

/// Generates `count` deterministic `nyc_taxis` documents and their exact oracle summary.
#[must_use]
pub fn generate_nyc_taxis(count: usize) -> (Vec<TaxiTrip>, TaxiOracle) {
    const PAYMENTS: &[&str] = &["CRD", "CSH", "NOC", "DIS"];
    const CABS: &[&str] = &["yellow", "green"];

    let mut docs = Vec::with_capacity(count);
    let mut high_total_count = 0_u64;
    let mut max_tip = 0.0_f64;
    let mut fare_sum = 0.0_f64;
    let mut payment_counts: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut cab_counts: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut near_midtown_count = 0_u64;

    // Reference point: Midtown Manhattan (40.7549, -73.9840).
    let ref_lat = 40.7549_f64;
    let ref_lon = -73.9840_f64;

    for i in 0..count {
        let hour = (i / 42) % 24;
        let minute = (i * 7) % 60;
        let pickup = format!("2026-06-01T{hour:02}:{minute:02}:00Z");
        let dropoff_min = (minute + 15) % 60;
        let dropoff_hr = (hour + usize::from(minute + 15 >= 60)) % 24;
        let dropoff = format!("2026-06-01T{dropoff_hr:02}:{dropoff_min:02}:00Z");

        let passenger_count = ((i % 4) + 1) as i64;
        let trip_distance = 0.5 + ((i % 20) as f64) * 0.75;
        let fare_amount = 5.0 + ((i % 50) as f64) * 1.5;
        let tip_amount = ((i % 25) as f64) * 0.5;
        let total_amount = fare_amount + tip_amount;
        let payment_type = PAYMENTS[i % PAYMENTS.len()];
        let cab_color = CABS[i % CABS.len()];

        // Place even indices near Midtown (~1-4 km), odd indices in outer boroughs/NJ (~15-30 km).
        let (pickup_lat, pickup_lon) = if i % 5 == 0 {
            (
                40.7500 + ((i % 10) as f64) * 0.001,
                -73.9900 + ((i % 10) as f64) * 0.001,
            )
        } else {
            (
                40.6000 + ((i % 10) as f64) * 0.005,
                -74.2000 + ((i % 10) as f64) * 0.005,
            )
        };

        if total_amount >= 50.0 {
            high_total_count += 1;
        }
        if tip_amount > max_tip {
            max_tip = tip_amount;
        }
        fare_sum += fare_amount;
        *payment_counts.entry(payment_type).or_insert(0) += 1;
        *cab_counts.entry(cab_color).or_insert(0) += 1;
        if haversine_km(ref_lat, ref_lon, pickup_lat, pickup_lon) <= 5.0 {
            near_midtown_count += 1;
        }

        docs.push(TaxiTrip {
            id: i,
            pickup_datetime: pickup,
            dropoff_datetime: dropoff,
            passenger_count,
            trip_distance,
            fare_amount,
            tip_amount,
            total_amount,
            payment_type,
            cab_color,
            pickup_lat,
            pickup_lon,
        });
    }

    (
        docs,
        TaxiOracle {
            total_docs: count as u64,
            high_total_count,
            max_tip,
            fare_sum,
            payment_counts,
            cab_counts,
            near_midtown_count,
        },
    )
}

/// Renders `nyc_taxis` documents into a `_bulk` NDJSON payload.
#[must_use]
pub fn nyc_taxis_bulk_ndjson(index: &str, docs: &[TaxiTrip]) -> String {
    let mut out = String::with_capacity(docs.len() * 256);
    for d in docs {
        out.push_str(&format!(
            "{{\"index\":{{\"_index\":\"{index}\",\"_id\":\"{}\"}}}}\n",
            d.id
        ));
        out.push_str(&format!(
            "{{\"pickup_datetime\":\"{}\",\"dropoff_datetime\":\"{}\",\"passenger_count\":{},\"trip_distance\":{:.2},\"fare_amount\":{:.2},\"tip_amount\":{:.2},\"total_amount\":{:.2},\"payment_type\":\"{}\",\"cab_color\":\"{}\",\"pickup_location\":{{\"lat\":{:.6},\"lon\":{:.6}}}}}\n",
            d.pickup_datetime,
            d.dropoff_datetime,
            d.passenger_count,
            d.trip_distance,
            d.fare_amount,
            d.tip_amount,
            d.total_amount,
            d.payment_type,
            d.cab_color,
            d.pickup_lat,
            d.pickup_lon
        ));
    }
    out
}

/// Single synthetic `http_logs` document.
#[derive(Debug, Clone)]
pub struct HttpLogDoc {
    pub id: usize,
    pub timestamp: String,
    pub clientip: &'static str,
    pub request: &'static str,
    pub status: i64,
    pub size: i64,
    pub method: &'static str,
}

/// Independent oracle expectations for `http_logs`.
#[derive(Debug, Clone)]
pub struct HttpLogOracle {
    pub total_docs: u64,
    pub status_200_count: u64,
    pub error_5xx_count: u64,
    pub phrase_index_count: u64,
    pub size_sum: f64,
    pub status_counts: BTreeMap<String, u64>,
    pub method_counts: BTreeMap<&'static str, u64>,
    pub subnet_10_count: u64,
    pub subnet_192_count: u64,
}

/// Generates `count` deterministic `http_logs` documents and their exact oracle summary.
#[must_use]
pub fn generate_http_logs(count: usize) -> (Vec<HttpLogDoc>, HttpLogOracle) {
    const IPS: &[&str] = &["10.0.0.1", "10.0.1.5", "192.168.1.10", "192.168.2.20"];
    const STATUSES: &[i64] = &[200, 200, 200, 404, 500];
    const METHODS: &[&str] = &["GET", "GET", "POST", "DELETE"];
    const REQUESTS: &[&str] = &[
        "GET /index.html HTTP/1.1",
        "POST /api/search HTTP/1.1",
        "GET /images/logo.png HTTP/1.1",
        "GET /api/health HTTP/1.1",
    ];

    let mut docs = Vec::with_capacity(count);
    let mut status_200_count = 0_u64;
    let mut error_5xx_count = 0_u64;
    let mut phrase_index_count = 0_u64;
    let mut size_sum = 0.0_f64;
    let mut status_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut method_counts: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut subnet_10_count = 0_u64;
    let mut subnet_192_count = 0_u64;

    for i in 0..count {
        let hour = i % 24;
        let minute = (i * 13) % 60;
        let timestamp = format!("2026-06-02T{hour:02}:{minute:02}:00Z");
        let clientip = IPS[i % IPS.len()];
        let status = STATUSES[i % STATUSES.len()];
        let method = METHODS[i % METHODS.len()];
        let request = REQUESTS[i % REQUESTS.len()];
        let size = (200 + (i % 100) * 50) as i64;

        if status == 200 {
            status_200_count += 1;
        }
        if status >= 500 {
            error_5xx_count += 1;
        }
        if request.contains("/index.html") {
            phrase_index_count += 1;
        }
        size_sum += size as f64;
        *status_counts.entry(status.to_string()).or_insert(0) += 1;
        *method_counts.entry(method).or_insert(0) += 1;
        if clientip.starts_with("10.") {
            subnet_10_count += 1;
        } else {
            subnet_192_count += 1;
        }

        docs.push(HttpLogDoc {
            id: i,
            timestamp,
            clientip,
            request,
            status,
            size,
            method,
        });
    }

    (
        docs,
        HttpLogOracle {
            total_docs: count as u64,
            status_200_count,
            error_5xx_count,
            phrase_index_count,
            size_sum,
            status_counts,
            method_counts,
            subnet_10_count,
            subnet_192_count,
        },
    )
}

/// Renders `http_logs` documents into a `_bulk` NDJSON payload.
#[must_use]
pub fn http_logs_bulk_ndjson(index: &str, docs: &[HttpLogDoc]) -> String {
    let mut out = String::with_capacity(docs.len() * 200);
    for d in docs {
        out.push_str(&format!(
            "{{\"index\":{{\"_index\":\"{index}\",\"_id\":\"{}\"}}}}\n",
            d.id
        ));
        out.push_str(&format!(
            "{{\"@timestamp\":\"{}\",\"clientip\":\"{}\",\"request\":\"{}\",\"status\":{},\"size\":{},\"method\":\"{}\"}}\n",
            d.timestamp, d.clientip, d.request, d.status, d.size, d.method
        ));
    }
    out
}

fn haversine_km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    const EARTH_RADIUS_KM: f64 = 6_371.008_8;
    let dlat = (lat2 - lat1).to_radians();
    let dlon = (lon2 - lon1).to_radians();
    let a = (dlat / 2.0).sin().powi(2)
        + lat1.to_radians().cos() * lat2.to_radians().cos() * (dlon / 2.0).sin().powi(2);
    2.0 * EARTH_RADIUS_KM * a.sqrt().asin()
}
