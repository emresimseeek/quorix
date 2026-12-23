//! The routing of a replicated document is kept in the copy, also after a refresh.

use super::*;

#[test]
fn a_replicated_batch_keeps_the_routing_of_its_documents() {
    let engine = SingleNodeEngine::new().expect("engine");
    let uuid = engine
        .create_index(
            "idx",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("index")
        .uuid;
    let op = |seq_no: u64, routing: Option<&str>| ReplicatedOp {
        seq_no,
        primary_term: 1,
        version: 1,
        id: format!("d{seq_no}"),
        kind: OpKind::Index {
            source: Bytes::from_static(br#"{"n":1}"#),
            routing: routing.map(str::to_owned),
        },
    };
    engine
        .apply_replicated_ops(&uuid, 1, vec![op(0, Some("r1")), op(1, None)], true)
        .expect("apply");
    let sec = SecurityContext::unrestricted();
    // After the refresh the routing comes from the segment, not from the pending write.
    let routed = engine
        .get_doc_with_security("idx", "d0", false, false, &sec)
        .expect("get")
        .expect("found");
    assert_eq!(routed.routing.as_deref(), Some("r1"));
    let plain = engine
        .get_doc_with_security("idx", "d1", false, false, &sec)
        .expect("get")
        .expect("found");
    assert_eq!(plain.routing, None);
}
