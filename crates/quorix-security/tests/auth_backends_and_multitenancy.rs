//! Integration tests for authentication domains and Dashboards multi-tenancy.

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr};
use std::sync::Arc;

use quorix_common::SimClock;
use quorix_security::{
    ApiKeyAuthenticator, ApiKeyScope, AuthBackendKind, AuthDomainAuthenticator, AuthDomainChain,
    AuthDomainConfig, AuthDomainError, AuthOutcome, AuthRequestContext, ClientCertAuthenticator,
    HttpAuthenticatorKind, InMemoryLdapDirectory, InMemorySecretProvider, JwkKey, JwkKeyMaterial,
    JwksCache, JwtAlgorithm, JwtConfig, JwtOidcAuthenticator, LdapAuthenticator, LdapConfig,
    LdapUserEntry, MultiTenancyResolver, ProxyAuthenticator, SamlAuthenticator, SamlConfig,
    SamlIdpKey, SigV4Authenticator, SigV4Config, SigV4Credential, SigV4CredentialStore,
    TenantAccessError, TenantAccessLevel, TenantPermission, UserIdentity, base64_decode,
    base64_encode, base64url_encode, build_signed_saml_response_hmac, sha256_hex,
    sigv4_sign_authorization_header,
};
use ring::hmac;
use ring::rand::SystemRandom;
use ring::signature::{ECDSA_P256_SHA256_FIXED_SIGNING, EcdsaKeyPair, KeyPair};
use zeroize::Zeroizing;

// Fixed test timestamp: 2026-12-20T00:00:00Z
const BASE_UNIX_SECS: u64 = 1_797_724_800;
const BASE_UNIX_MS: u64 = BASE_UNIX_SECS * 1_000;

fn base_ctx() -> AuthRequestContext {
    AuthRequestContext {
        headers: BTreeMap::new(),
        method: "GET".to_string(),
        path: "/orders/_search".to_string(),
        query: String::new(),
        body_sha256_hex: sha256_hex(b""),
        client_cert_dn: None,
        remote_ip: IpAddr::V4(Ipv4Addr::new(10, 0, 0, 5)),
    }
}

fn sign_hs256_jwt(kid: &str, claims: &serde_json::Value, secret: &[u8]) -> String {
    let header = serde_json::json!({ "alg": "HS256", "kid": kid, "typ": "JWT" });
    let h = base64url_encode(serde_json::to_vec(&header).unwrap().as_slice());
    let p = base64url_encode(serde_json::to_vec(claims).unwrap().as_slice());
    let signing_input = format!("{h}.{p}");
    let key = hmac::Key::new(hmac::HMAC_SHA256, secret);
    let sig = hmac::sign(&key, signing_input.as_bytes());
    format!("{signing_input}.{}", base64url_encode(sig.as_ref()))
}

fn sign_es256_jwt(kid: &str, claims: &serde_json::Value, keypair: &EcdsaKeyPair) -> String {
    let header = serde_json::json!({ "alg": "ES256", "kid": kid, "typ": "JWT" });
    let h = base64url_encode(serde_json::to_vec(&header).unwrap().as_slice());
    let p = base64url_encode(serde_json::to_vec(claims).unwrap().as_slice());
    let signing_input = format!("{h}.{p}");
    let rng = SystemRandom::new();
    let sig = keypair.sign(&rng, signing_input.as_bytes()).unwrap();
    format!("{signing_input}.{}", base64url_encode(sig.as_ref()))
}

#[test]
fn jwt_oidc_supports_hs256_rs256_es256_and_live_jwks_rotation() {
    let clock = Arc::new(SimClock::new(BASE_UNIX_MS));
    let secret_v1 = b"super-secret-hs256-key-v1-bytes!!";
    let secret_v2 = b"super-secret-hs256-key-v2-bytes!!";

    // Static test-only RSA-2048 PKCS#1 DER public key and matching signed RS256 token.
    const TEST_RS256_PUB_DER_B64: &str = "MIIBCgKCAQEAxkrc2kgD7TRdOEhgGxsaE+GeCkFWNXEC5uWUJLfWEpQk1CVaAFkGXtSmlriP/aVOAZsSic5Wi3kExd+jc+PJrtHUQklkUHK9FLe/Iq8SpZxVOLTP6b0IDjiKG3MXcCzy2o9q7UR1nd6Q5Z1Zc67li5jSF3oJxq1z63roMYSy353uxdEUwTzOkkjhZA6YLopwEJVrMaL1hA39W4LnvkS2z1+ibQCnvO++oEZNtyVXPpgeZ7cZB1+lf8vymtIJW2P6b1Ah1/nvQvIi1daonOXRHkb4zYoF8+21FLa2kfh8wptb6cOgjKT4GEA/MEJRaAboeiwFb7BRTPXGGKNqUaBNMwIDAQAB";
    const TEST_RS256_TOKEN: &str = "eyJhbGciOiJSUzI1NiIsImtpZCI6InJzYS1rMSIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJyc2EtdXNlciIsImlzcyI6Imh0dHBzOi8vaWRwLmV4YW1wbGUuY29tIiwiYXVkIjoicXVvcml4Iiwicm9sZXMiOlsiYW5hbHlzdCJdLCJleHAiOjE4OTM0NTYwMDB9.UX5HpwwRys4ZqX1YvjIB0O7GNnzojLv_ExGKAwnleLzCKX4rb1KQwrnqFspXxBOUjWoxP434M-EX24tvBRpxvsKsXgcU4rR6jTxxKng4dIE9SSk9WXmbrbH_zmvIyCrEUkPxxtIUK5VtPbCx0aYlJDR0_PU9-MP_VsZd0_LDj6GTc79fqdF2NsZ8DGiU1k3gmwRtGDp8lyQ3abi_EYiCUiRV-A_daPXuYgYMqN0UFfUpjlkGBrdmEU582AUHTq--rIChxUZDNGmzVdy-J1IePdTNEtHWa16ey3S6J-0AeFL1jUNFdPtZxc7cTqoqxpHHIfLTbSHJAMQAMRyAXZbdNg";

    let rng = SystemRandom::new();
    let es_pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, &rng).unwrap();
    let es_keypair =
        EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, es_pkcs8.as_ref(), &rng)
            .unwrap();

    let jwks = Arc::new(JwksCache::new(vec![
        JwkKey {
            kid: "key-v1".to_string(),
            algorithm: JwtAlgorithm::HS256,
            material: JwkKeyMaterial::Hmac(Zeroizing::new(secret_v1.to_vec())),
        },
        JwkKey {
            kid: "rsa-k1".to_string(),
            algorithm: JwtAlgorithm::RS256,
            material: JwkKeyMaterial::RsaPkcs1Der(base64_decode(TEST_RS256_PUB_DER_B64).unwrap()),
        },
        JwkKey {
            kid: "es-k1".to_string(),
            algorithm: JwtAlgorithm::ES256,
            material: JwkKeyMaterial::EcP256Uncompressed(es_keypair.public_key().as_ref().to_vec()),
        },
    ]));

    let auth = JwtOidcAuthenticator::new(
        JwtConfig {
            domain_name: "jwt_oidc".to_string(),
            issuer: Some("https://idp.example.com".to_string()),
            audience: Some("quorix".to_string()),
            subject_key: "sub".to_string(),
            roles_key: "roles".to_string(),
            clock_skew_secs: 30,
            allowed_algorithms: vec![
                JwtAlgorithm::HS256,
                JwtAlgorithm::RS256,
                JwtAlgorithm::ES256,
            ],
        },
        Arc::clone(&jwks),
        clock.clone(),
    );

    // 1. HS256 valid token with key-v1
    let claims_v1 = serde_json::json!({
        "sub": "alice",
        "iss": "https://idp.example.com",
        "aud": "quorix",
        "roles": ["sre", "reader"],
        "exp": BASE_UNIX_SECS + 300
    });
    let tok_v1 = sign_hs256_jwt("key-v1", &claims_v1, secret_v1);
    let mut ctx = base_ctx();
    ctx.headers
        .insert("Authorization".to_string(), format!("Bearer {tok_v1}"));
    match auth.authenticate(&ctx) {
        AuthOutcome::Authenticated(id) => {
            assert_eq!(id.username, "alice");
            assert_eq!(id.backend_roles, vec!["sre", "reader"]);
        }
        other => panic!("expected HS256 auth success, got {other:?}"),
    }

    // 2. RS256 valid token
    let mut rsa_ctx = base_ctx();
    rsa_ctx.headers.insert(
        "authorization".to_string(),
        format!("Bearer {TEST_RS256_TOKEN}"),
    );
    match auth.authenticate(&rsa_ctx) {
        AuthOutcome::Authenticated(id) => {
            assert_eq!(id.username, "rsa-user");
            assert_eq!(id.backend_roles, vec!["analyst"]);
        }
        other => panic!("expected RS256 auth success, got {other:?}"),
    }

    // 3. ES256 valid token
    let es_claims = serde_json::json!({
        "sub": "ec-user",
        "iss": "https://idp.example.com",
        "aud": ["quorix", "dashboards"],
        "roles": ["security_admin"],
        "exp": BASE_UNIX_SECS + 300
    });
    let es_tok = sign_es256_jwt("es-k1", &es_claims, &es_keypair);
    let mut es_ctx = base_ctx();
    es_ctx
        .headers
        .insert("authorization".to_string(), format!("Bearer {es_tok}"));
    match auth.authenticate(&es_ctx) {
        AuthOutcome::Authenticated(id) => {
            assert_eq!(id.username, "ec-user");
            assert_eq!(id.backend_roles, vec!["security_admin"]);
        }
        other => panic!("expected ES256 auth success, got {other:?}"),
    }

    // 4. Wrong audience rejected (403)
    let bad_aud_claims = serde_json::json!({
        "sub": "alice",
        "iss": "https://idp.example.com",
        "aud": "other-service",
        "exp": BASE_UNIX_SECS + 300
    });
    let bad_aud_tok = sign_hs256_jwt("key-v1", &bad_aud_claims, secret_v1);
    let mut bad_aud_ctx = base_ctx();
    bad_aud_ctx
        .headers
        .insert("authorization".to_string(), format!("Bearer {bad_aud_tok}"));
    assert!(matches!(
        auth.authenticate(&bad_aud_ctx),
        AuthOutcome::Rejected(AuthDomainError::Forbidden(_))
    ));

    // 5. Wrong signature rejected (401)
    let bad_sig_tok = sign_hs256_jwt("key-v1", &claims_v1, b"wrong-secret-key-bytes!!!!!!!!!!");
    let mut bad_sig_ctx = base_ctx();
    bad_sig_ctx
        .headers
        .insert("authorization".to_string(), format!("Bearer {bad_sig_tok}"));
    assert!(matches!(
        auth.authenticate(&bad_sig_ctx),
        AuthOutcome::Rejected(AuthDomainError::InvalidSignature(_))
    ));

    // 6. Live JWKS rotation: key-v1 -> key-v2
    jwks.rotate_keys(vec![JwkKey {
        kid: "key-v2".to_string(),
        algorithm: JwtAlgorithm::HS256,
        material: JwkKeyMaterial::Hmac(Zeroizing::new(secret_v2.to_vec())),
    }]);
    assert!(matches!(
        auth.authenticate(&ctx),
        AuthOutcome::Rejected(AuthDomainError::InvalidSignature(_))
    ));
    let tok_v2 = sign_hs256_jwt("key-v2", &claims_v1, secret_v2);
    let mut ctx_v2 = base_ctx();
    ctx_v2
        .headers
        .insert("authorization".to_string(), format!("Bearer {tok_v2}"));
    assert!(matches!(
        auth.authenticate(&ctx_v2),
        AuthOutcome::Authenticated(id) if id.username == "alice"
    ));

    // 7. Expired token rejected
    clock.advance_ms(600_000);
    assert!(matches!(
        auth.authenticate(&ctx_v2),
        AuthOutcome::Rejected(AuthDomainError::Expired(_))
    ));
}

#[test]
fn saml_2_0_validates_signature_expiry_and_replay_protection() {
    let clock = Arc::new(SimClock::new(BASE_UNIX_MS));
    let idp_secret = b"saml-idp-hmac-signing-secret-001";
    let auth = SamlAuthenticator::new(
        SamlConfig {
            domain_name: "saml_idp".to_string(),
            audience: Some("https://quorix.local/saml".to_string()),
            roles_attribute: "roles".to_string(),
            clock_skew_secs: 30,
            max_replay_ids: 1024,
            idp_key: SamlIdpKey::HmacSha256(Zeroizing::new(idp_secret.to_vec())),
        },
        clock.clone(),
    );

    let valid_saml = build_signed_saml_response_hmac(
        "_assert-001",
        Some("_req-100"),
        "bob@example.com",
        "https://quorix.local/saml",
        "2026-12-19T23:55:00Z",
        "2026-12-20T00:05:00Z",
        "roles",
        &["ops", "dashboards_user"],
        idp_secret,
    );
    let mut ctx = base_ctx();
    ctx.headers
        .insert("x-saml-response".to_string(), valid_saml.clone());
    match auth.authenticate(&ctx) {
        AuthOutcome::Authenticated(id) => {
            assert_eq!(id.username, "bob@example.com");
            assert_eq!(id.backend_roles, vec!["ops", "dashboards_user"]);
        }
        other => panic!("expected SAML auth success, got {other:?}"),
    }

    // Replayed assertion ID rejected fail-closed
    assert!(matches!(
        auth.authenticate(&ctx),
        AuthOutcome::Rejected(AuthDomainError::ReplayDetected(_))
    ));

    // Tampered XML rejected (digest mismatch)
    let raw_xml = String::from_utf8(base64_decode(&valid_saml).unwrap()).unwrap();
    let tampered = base64_encode(
        raw_xml
            .replace("bob@example.com", "evil@example.com")
            .as_bytes(),
    );
    let mut tampered_ctx = base_ctx();
    tampered_ctx
        .headers
        .insert("x-saml-response".to_string(), tampered);
    assert!(matches!(
        auth.authenticate(&tampered_ctx),
        AuthOutcome::Rejected(AuthDomainError::InvalidSignature(_))
    ));

    // Expired NotOnOrAfter rejected
    let expired_saml = build_signed_saml_response_hmac(
        "_assert-002",
        None,
        "bob@example.com",
        "https://quorix.local/saml",
        "2026-12-19T22:00:00Z",
        "2026-12-19T23:00:00Z",
        "roles",
        &["ops"],
        idp_secret,
    );
    let mut exp_ctx = base_ctx();
    exp_ctx
        .headers
        .insert("x-saml-response".to_string(), expired_saml);
    assert!(matches!(
        auth.authenticate(&exp_ctx),
        AuthOutcome::Rejected(AuthDomainError::Expired(_))
    ));
}

#[test]
fn ldap_ad_authenticates_maps_groups_and_redacts_bind_secret() {
    let dir = Arc::new(InMemoryLdapDirectory::new());
    dir.set_bind_account("cn=svc-quorix,dc=example,dc=com", "ultra-secret-bind-pw");
    dir.insert_user(
        LdapUserEntry {
            dn: "uid=carol,ou=users,dc=example,dc=com".to_string(),
            username: "carol".to_string(),
            groups: vec!["CN=QuorixAdmins,OU=Groups,DC=example,DC=com".to_string()],
            attributes: BTreeMap::from([("dept".to_string(), "platform".to_string())]),
        },
        "carol-pass-123",
    );

    let secrets = Arc::new(InMemorySecretProvider::new());
    secrets.set_secret("ldap.bind_password", "ultra-secret-bind-pw");

    let mut group_role_mapping = BTreeMap::new();
    group_role_mapping.insert(
        "CN=QuorixAdmins,OU=Groups,DC=example,DC=com".to_string(),
        vec!["all_access".to_string(), "cluster_admin".to_string()],
    );

    let auth = LdapAuthenticator::new(
        LdapConfig {
            domain_name: "ldap_ad".to_string(),
            user_dn_template: "uid={0},ou=users,dc=example,dc=com".to_string(),
            bind_dn: Some("cn=svc-quorix,dc=example,dc=com".to_string()),
            bind_password_secret_key: Some("ldap.bind_password".to_string()),
            group_role_mapping,
        },
        Arc::clone(&dir) as _,
        Arc::clone(&secrets) as _,
    );

    // Debug output must never leak plaintext bind secret
    assert!(!format!("{auth:?}").contains("ultra-secret-bind-pw"));
    assert!(!format!("{secrets:?}").contains("ultra-secret-bind-pw"));

    let mut ctx = base_ctx();
    ctx.headers.insert(
        "Authorization".to_string(),
        format!("Basic {}", base64_encode(b"carol:carol-pass-123")),
    );
    match auth.authenticate(&ctx) {
        AuthOutcome::Authenticated(id) => {
            assert_eq!(id.username, "carol");
            assert_eq!(id.backend_roles, vec!["all_access", "cluster_admin"]);
            assert_eq!(
                id.attributes.get("dept").map(String::as_str),
                Some("platform")
            );
        }
        other => panic!("expected LDAP auth success, got {other:?}"),
    }

    // Wrong user password rejected
    let mut bad_user = base_ctx();
    bad_user.headers.insert(
        "Authorization".to_string(),
        format!("Basic {}", base64_encode(b"carol:wrong-password")),
    );
    assert!(matches!(
        auth.authenticate(&bad_user),
        AuthOutcome::Rejected(AuthDomainError::InvalidCredentials(_))
    ));

    // Wrong service bind password rejected
    secrets.set_secret("ldap.bind_password", "tampered-bind-pw");
    assert!(matches!(
        auth.authenticate(&ctx),
        AuthOutcome::Rejected(AuthDomainError::InvalidCredentials(_))
    ));
}

#[test]
fn api_key_and_aws_sigv4_auth_lifecycle_and_tamper_rejection() {
    let clock = Arc::new(SimClock::new(BASE_UNIX_MS));

    // --- API Key ---
    let api_auth = ApiKeyAuthenticator::new("api_key", clock.clone());
    let token = api_auth.register_key(
        "ak-1",
        "very-long-api-key-secret",
        "ci-bot",
        vec!["unscoped_role".to_string()],
        Some(60_000),
        ApiKeyScope {
            allowed_roles: vec!["ingest_only".to_string()],
            allowed_tenants: vec!["team-alpha".to_string()],
        },
    );

    let mut ak_ctx = base_ctx();
    ak_ctx.headers.insert(
        "Authorization".to_string(),
        format!("ApiKey {}", token.as_str()),
    );
    match api_auth.authenticate(&ak_ctx) {
        AuthOutcome::Authenticated(id) => {
            assert_eq!(id.username, "ci-bot");
            assert_eq!(id.backend_roles, vec!["ingest_only"]);
            assert_eq!(
                id.attributes.get("api_key_tenants").map(String::as_str),
                Some("team-alpha")
            );
        }
        other => panic!("expected ApiKey auth success, got {other:?}"),
    }

    // Expire API key
    clock.advance_ms(61_000);
    assert!(matches!(
        api_auth.authenticate(&ak_ctx),
        AuthOutcome::Rejected(AuthDomainError::Expired(_))
    ));

    // Revoke API key (takes precedence even if not expired)
    let token2 = api_auth.register_key(
        "ak-2",
        "another-secret",
        "ci-bot-2",
        vec!["reader".to_string()],
        None,
        ApiKeyScope::default(),
    );
    assert!(api_auth.revoke_key("ak-2"));
    let mut ak2_ctx = base_ctx();
    ak2_ctx.headers.insert(
        "Authorization".to_string(),
        format!("ApiKey {}", token2.as_str()),
    );
    assert!(matches!(
        api_auth.authenticate(&ak2_ctx),
        AuthOutcome::Rejected(AuthDomainError::Revoked(_))
    ));

    // --- AWS SigV4 ---
    let sigv4_clock = Arc::new(SimClock::new(BASE_UNIX_MS));
    let store = Arc::new(SigV4CredentialStore::new());
    store.insert(
        "AKIAIOSFODNN7EXAMPLE",
        SigV4Credential {
            secret_key: Zeroizing::new("wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".to_string()),
            username: "arn:aws:iam::123456789012:user/quorix".to_string(),
            backend_roles: vec!["aws_reader".to_string()],
            attributes: BTreeMap::new(),
        },
    );
    assert!(!format!("{store:?}").contains("EXAMPLEKEY"));

    let sigv4_auth = SigV4Authenticator::new(
        SigV4Config {
            domain_name: "aws_sigv4".to_string(),
            expected_region: "us-east-1".to_string(),
            expected_service: "es".to_string(),
            max_clock_skew_secs: 900,
        },
        store,
        sigv4_clock.clone(),
    );

    let payload = br#"{"query":{"match_all":{}}}"#;
    let payload_hash = sha256_hex(payload);
    let amz_date = "20261220T000000Z";
    let mut headers = BTreeMap::new();
    headers.insert("host".to_string(), "search.example.com".to_string());
    headers.insert("x-amz-date".to_string(), amz_date.to_string());
    let auth_header = sigv4_sign_authorization_header(
        "AKIAIOSFODNN7EXAMPLE",
        "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        amz_date,
        "us-east-1",
        "es",
        "POST",
        "/orders/_search",
        "",
        &headers,
        &["host", "x-amz-date"],
        &payload_hash,
    );
    headers.insert("authorization".to_string(), auth_header);

    let mut sigv4_ctx = AuthRequestContext {
        headers,
        method: "POST".to_string(),
        path: "/orders/_search".to_string(),
        query: String::new(),
        body_sha256_hex: payload_hash,
        client_cert_dn: None,
        remote_ip: IpAddr::V4(Ipv4Addr::new(10, 0, 1, 10)),
    };

    match sigv4_auth.authenticate(&sigv4_ctx) {
        AuthOutcome::Authenticated(id) => {
            assert_eq!(id.username, "arn:aws:iam::123456789012:user/quorix");
            assert_eq!(id.backend_roles, vec!["aws_reader"]);
        }
        other => panic!("expected SigV4 auth success, got {other:?}"),
    }

    // Tampered payload rejected
    let orig_hash = sigv4_ctx.body_sha256_hex.clone();
    sigv4_ctx.body_sha256_hex = sha256_hex(b"tampered");
    assert!(matches!(
        sigv4_auth.authenticate(&sigv4_ctx),
        AuthOutcome::Rejected(AuthDomainError::InvalidSignature(_))
    ));

    // Expired timestamp (>15 min skew) rejected
    sigv4_ctx.body_sha256_hex = orig_hash;
    sigv4_clock.advance_ms(901_000);
    assert!(matches!(
        sigv4_auth.authenticate(&sigv4_ctx),
        AuthOutcome::Rejected(AuthDomainError::Expired(_))
    ));
}

#[test]
fn auth_domain_chain_order_and_proxy_client_cert_boundaries() {
    let clock = Arc::new(SimClock::new(BASE_UNIX_MS));
    let api_auth = Arc::new(ApiKeyAuthenticator::new("api_key", clock.clone()));
    let api_tok = api_auth.register_key(
        "k1",
        "secret",
        "api-user",
        vec!["api_role".to_string()],
        None,
        ApiKeyScope::default(),
    );

    let jwks = Arc::new(JwksCache::new(vec![JwkKey {
        kid: "j1".to_string(),
        algorithm: JwtAlgorithm::HS256,
        material: JwkKeyMaterial::Hmac(Zeroizing::new(
            b"jwt-chain-secret-key-0123456789!".to_vec(),
        )),
    }]));
    let jwt_auth = Arc::new(JwtOidcAuthenticator::new(
        JwtConfig {
            domain_name: "jwt".to_string(),
            ..JwtConfig::default()
        },
        jwks,
        clock,
    ));
    let trusted_proxy = IpAddr::V4(Ipv4Addr::new(10, 10, 0, 1));
    let proxy_auth = Arc::new(ProxyAuthenticator::new("proxy", vec![trusted_proxy]));
    let cert_auth = Arc::new(
        ClientCertAuthenticator::new("client_cert")
            .with_ou_role_mapping("SRE", vec!["cluster_ops".to_string()]),
    );

    // Intentionally pass out of order to verify sorting by `order`.
    let chain = AuthDomainChain::new(vec![
        (
            AuthDomainConfig {
                name: "client_cert".to_string(),
                order: 4,
                challenge: false,
                enabled: true,
                http_authenticator: HttpAuthenticatorKind::ClientCert,
                backend: AuthBackendKind::Noop,
            },
            cert_auth,
        ),
        (
            AuthDomainConfig {
                name: "proxy".to_string(),
                order: 3,
                challenge: false,
                enabled: true,
                http_authenticator: HttpAuthenticatorKind::Proxy,
                backend: AuthBackendKind::Noop,
            },
            proxy_auth,
        ),
        (
            AuthDomainConfig {
                name: "api_key".to_string(),
                order: 1,
                challenge: false,
                enabled: true,
                http_authenticator: HttpAuthenticatorKind::ApiKey,
                backend: AuthBackendKind::Internal,
            },
            api_auth,
        ),
        (
            AuthDomainConfig {
                name: "jwt".to_string(),
                order: 2,
                challenge: true,
                enabled: true,
                http_authenticator: HttpAuthenticatorKind::Jwt,
                backend: AuthBackendKind::Oidc,
            },
            jwt_auth,
        ),
    ]);

    let order: Vec<&str> = chain.configs().iter().map(|c| c.name.as_str()).collect();
    assert_eq!(order, vec!["api_key", "jwt", "proxy", "client_cert"]);

    // ApiKey wins over proxy/client_cert when present
    let mut ctx = base_ctx();
    ctx.remote_ip = trusted_proxy;
    ctx.headers.insert(
        "Authorization".to_string(),
        format!("ApiKey {}", api_tok.as_str()),
    );
    ctx.headers
        .insert("x-proxy-user".to_string(), "proxy-user".to_string());
    ctx.client_cert_dn = Some("CN=cert-user,OU=SRE,O=Quorix".to_string());
    let (dom, id) = chain.authenticate_with_domain(&ctx).unwrap();
    assert_eq!(dom, "api_key");
    assert_eq!(id.username, "api-user");

    // Trusted proxy succeeds when ApiKey/JWT absent
    let mut proxy_ctx = base_ctx();
    proxy_ctx.remote_ip = trusted_proxy;
    proxy_ctx
        .headers
        .insert("x-proxy-user".to_string(), "proxy-user".to_string());
    proxy_ctx
        .headers
        .insert("x-proxy-roles".to_string(), "r1, r2".to_string());
    let (dom, id) = chain.authenticate_with_domain(&proxy_ctx).unwrap();
    assert_eq!(dom, "proxy");
    assert_eq!(id.backend_roles, vec!["r1", "r2"]);

    // Untrusted proxy IP rejected (403)
    let mut untrusted_ctx = base_ctx();
    untrusted_ctx.remote_ip = IpAddr::V4(Ipv4Addr::new(192, 168, 99, 99));
    untrusted_ctx
        .headers
        .insert("x-proxy-user".to_string(), "spoofed".to_string());
    let err = chain.authenticate(&untrusted_ctx).unwrap_err();
    assert_eq!(err.status_code(), 403);
    assert!(matches!(err, AuthDomainError::UntrustedProxy(_)));

    // ClientCert fallback extracts CN and maps OU
    let mut cert_ctx = base_ctx();
    cert_ctx.client_cert_dn = Some("CN=node-admin,OU=SRE,O=Quorix".to_string());
    let (dom, id) = chain.authenticate_with_domain(&cert_ctx).unwrap();
    assert_eq!(dom, "client_cert");
    assert_eq!(id.username, "node-admin");
    assert_eq!(id.backend_roles, vec!["cluster_ops"]);

    // No credentials -> 401 MissingCredentials
    let err = chain.authenticate(&base_ctx()).unwrap_err();
    assert_eq!(err.status_code(), 401);
    assert_eq!(err, AuthDomainError::MissingCredentials);
}

#[test]
fn dashboards_multitenancy_enforces_isolation_and_readonly_writes() {
    let resolver = MultiTenancyResolver::new();
    let user_a = UserIdentity::new("tenant-a-user");
    let user_b = UserIdentity::new("tenant-b-user");

    let perms_a = vec![TenantPermission {
        tenant_patterns: vec![
            "__user__".to_string(),
            "team-alpha".to_string(),
            "global_tenant".to_string(),
        ],
        allowed_actions: vec!["kibana_all_write".to_string()],
    }];
    let perms_b = vec![
        TenantPermission {
            tenant_patterns: vec!["__user__".to_string(), "team-beta".to_string()],
            allowed_actions: vec!["kibana_all_write".to_string()],
        },
        TenantPermission {
            tenant_patterns: vec!["global_tenant".to_string()],
            allowed_actions: vec!["kibana_all_read".to_string()],
        },
    ];

    // Simulated saved-object store keyed by isolated physical index name.
    let mut store: BTreeMap<String, Vec<String>> = BTreeMap::new();

    // Tenant A writes into Private and Custom("team-alpha")
    let a_private = resolver
        .resolve(Some("__user__"), &user_a, &perms_a)
        .unwrap();
    assert_eq!(a_private.access, TenantAccessLevel::ReadWrite);
    resolver.authorize_write(&a_private).unwrap();
    store
        .entry(a_private.physical_index(".kibana"))
        .or_default()
        .push("a-private-dashboard".to_string());

    let a_alpha = resolver
        .resolve(Some("team-alpha"), &user_a, &perms_a)
        .unwrap();
    store
        .entry(a_alpha.physical_index(".kibana"))
        .or_default()
        .push("a-alpha-vis".to_string());

    // Tenant B queries Global, Private, and Custom("team-beta") -> sees 0 objects from Tenant A
    let b_global = resolver.resolve(Some(""), &user_b, &perms_b).unwrap();
    assert_eq!(b_global.physical_index(".kibana"), ".kibana");
    assert_eq!(b_global.access, TenantAccessLevel::ReadOnly);
    assert!(!store.contains_key(&b_global.physical_index(".kibana")));

    // ReadOnly tenant rejects writes with 403
    let write_err = resolver.authorize_write(&b_global).unwrap_err();
    assert_eq!(write_err.status_code(), 403);
    assert!(matches!(write_err, TenantAccessError::ReadOnly { .. }));

    let b_private = resolver
        .resolve(Some("__user__"), &user_b, &perms_b)
        .unwrap();
    assert_ne!(
        a_private.physical_index(".kibana"),
        b_private.physical_index(".kibana")
    );
    assert!(!store.contains_key(&b_private.physical_index(".kibana")));

    let b_beta = resolver
        .resolve(Some("team-beta"), &user_b, &perms_b)
        .unwrap();
    assert_ne!(
        a_alpha.physical_index(".kibana"),
        b_beta.physical_index(".kibana")
    );
    assert!(!store.contains_key(&b_beta.physical_index(".kibana")));

    // Tenant B cannot even resolve Tenant A's custom tenant (403 Forbidden)
    let forbidden = resolver
        .resolve(Some("team-alpha"), &user_b, &perms_b)
        .unwrap_err();
    assert_eq!(forbidden.status_code(), 403);
    assert!(matches!(forbidden, TenantAccessError::Forbidden { .. }));
}
