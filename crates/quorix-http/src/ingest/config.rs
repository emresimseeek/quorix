//! Configuration checks of ingest processors: which properties a processor reads, their types,
//! and the errors a bad configuration answers (`parse_exception` with the processor as context).

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::QuorixError;

use crate::ingest::doc::IngestValue;

/// A pipeline or processor definition that cannot be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError {
    /// What is wrong, without the property prefix.
    pub reason: String,
    /// Type of the processor the error belongs to.
    pub processor_type: Option<String>,
    /// Tag of the processor.
    pub tag: Option<String>,
    /// Property the error is about.
    pub property: Option<String>,
    /// Underlying script compile failure, when a processor `script` or `if` did not compile.
    pub script_error: Option<Box<QuorixError>>,
}

impl ConfigError {
    /// Error without a processor, e.g. one of the pipeline itself.
    #[must_use]
    pub fn plain(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            processor_type: None,
            tag: None,
            property: None,
            script_error: None,
        }
    }

    /// Error about `property` of a processor; the message starts with `[property]`.
    #[must_use]
    pub fn property(
        kind: &str,
        tag: Option<&str>,
        property: &str,
        reason: impl AsRef<str>,
    ) -> Self {
        Self {
            reason: format!("[{property}] {}", reason.as_ref()),
            processor_type: (!kind.is_empty()).then(|| kind.to_owned()),
            tag: tag.map(str::to_owned),
            property: Some(property.to_owned()),
            script_error: None,
        }
    }

    /// Error about a processor as a whole.
    #[must_use]
    pub fn processor(kind: &str, tag: Option<&str>, reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            processor_type: Some(kind.to_owned()),
            tag: tag.map(str::to_owned),
            property: None,
            script_error: None,
        }
    }

    /// Script compile error attached to a processor.
    #[must_use]
    pub fn script(kind: &str, tag: Option<&str>, err: QuorixError) -> Self {
        Self {
            reason: err.formatted_reason().into_owned(),
            processor_type: Some(kind.to_owned()),
            tag: tag.map(str::to_owned),
            property: None,
            script_error: Some(Box::new(err)),
        }
    }

    /// The error as a JSON object body like OpenSearch prints a `parse_exception` or
    /// `script_exception`.
    #[must_use]
    pub fn to_error_json(&self) -> String {
        if let Some(ref err) = self.script_error {
            let env = crate::server::err_to_http_envelope(err);
            let mut val = serde_json::to_value(&env).unwrap_or(serde_json::Value::Null);
            if let Some(proc_type) = &self.processor_type
                && let Some(err_obj) = val
                    .get_mut("error")
                    .and_then(serde_json::Value::as_object_mut)
            {
                err_obj.insert(
                    "processor_type".to_owned(),
                    serde_json::Value::String(proc_type.clone()),
                );
                if let Some(roots) = err_obj
                    .get_mut("root_cause")
                    .and_then(serde_json::Value::as_array_mut)
                {
                    for rc in roots {
                        if let Some(rc_obj) = rc.as_object_mut() {
                            rc_obj.insert(
                                "processor_type".to_owned(),
                                serde_json::Value::String(proc_type.clone()),
                            );
                        }
                    }
                }
            }
            return val.to_string();
        }
        use crate::json_out::{write_json_str, write_key};
        let mut out = Vec::with_capacity(256);
        let mut cause = Vec::with_capacity(128);
        write_key(&mut cause, "type");
        write_json_str(&mut cause, "parse_exception");
        cause.push(b',');
        write_key(&mut cause, "reason");
        write_json_str(&mut cause, &self.reason);
        for (key, val) in [
            ("processor_type", &self.processor_type),
            ("processor_tag", &self.tag),
            ("property_name", &self.property),
        ] {
            if let Some(v) = val {
                cause.push(b',');
                write_key(&mut cause, key);
                write_json_str(&mut cause, v);
            }
        }
        out.extend_from_slice(b"{\"error\":{\"root_cause\":[{");
        out.extend_from_slice(&cause);
        out.extend_from_slice(b"}],");
        out.extend_from_slice(&cause);
        out.extend_from_slice(b"},\"status\":400}");
        String::from_utf8(out).unwrap_or_default()
    }
}

impl From<ConfigError> for QuorixError {
    fn from(err: ConfigError) -> Self {
        if let Some(script_err) = err.script_error {
            *script_err
        } else {
            QuorixError::IllegalArgument { reason: err.reason }
        }
    }
}

/// How one property of a processor is read.
#[derive(Debug, Clone, Copy)]
pub enum Spec {
    /// Required string.
    ReqStr,
    /// Optional string.
    OptStr,
    /// Optional boolean.
    Bool,
    /// Optional integer.
    OptInt,
    /// Required value of any type, `null` counts as missing.
    ReqAny,
    /// Optional value of any type.
    OptAny,
    /// Required list.
    ReqList,
    /// Optional list.
    OptList,
    /// Optional object.
    OptMap,
}

use Spec::{Bool, OptAny, OptInt, OptList, OptMap, OptStr, ReqAny, ReqList, ReqStr};

/// Keys every processor reads itself.
pub const COMMON_KEYS: [&str; 5] = ["tag", "description", "ignore_failure", "if", "on_failure"];

const STRING_PROCESSOR: &[(&str, Spec)] = &[
    ("field", ReqStr),
    ("ignore_missing", Bool),
    ("target_field", OptStr),
];

/// The properties of `kind`, `None` for processors that are not checked (plugin processors).
#[must_use]
pub fn schema(kind: &str) -> Option<&'static [(&'static str, Spec)]> {
    Some(match kind {
        "set" => &[
            ("field", ReqStr),
            ("value", ReqAny),
            ("override", Bool),
            ("ignore_empty_value", Bool),
        ],
        "remove" => &[
            ("field", OptAny),
            ("exclude_field", OptAny),
            ("ignore_missing", Bool),
        ],
        "rename" => &[
            ("field", ReqStr),
            ("target_field", ReqStr),
            ("ignore_missing", Bool),
            ("override_target", Bool),
        ],
        "append" => &[
            ("field", ReqStr),
            ("value", ReqAny),
            ("allow_duplicates", Bool),
        ],
        "convert" => &[
            ("field", ReqStr),
            ("type", ReqStr),
            ("target_field", OptStr),
            ("ignore_missing", Bool),
        ],
        "lowercase" | "uppercase" | "trim" | "urldecode" | "bytes" | "html_strip" => {
            STRING_PROCESSOR
        }
        "split" => &[
            ("field", ReqStr),
            ("ignore_missing", Bool),
            ("preserve_trailing", Bool),
            ("target_field", OptStr),
            ("separator", ReqStr),
        ],
        "split_to_fields" => &[
            ("field", ReqStr),
            ("separator", ReqStr),
            ("target_fields", ReqList),
            ("ignore_missing", Bool),
            ("preserve_trailing", Bool),
        ],
        "join" => &[
            ("field", ReqStr),
            ("separator", ReqStr),
            ("target_field", OptStr),
        ],
        "gsub" => &[
            ("field", ReqStr),
            ("pattern", ReqStr),
            ("replacement", ReqStr),
            ("target_field", OptStr),
            ("ignore_missing", Bool),
        ],
        "kv" => &[
            ("field", ReqStr),
            ("target_field", OptStr),
            ("field_split", ReqStr),
            ("value_split", ReqStr),
            ("trim_key", OptStr),
            ("trim_value", OptStr),
            ("prefix", OptStr),
            ("strip_brackets", Bool),
            ("include_keys", OptList),
            ("exclude_keys", OptList),
            ("ignore_missing", Bool),
        ],
        "dissect" => &[
            ("field", ReqStr),
            ("pattern", ReqStr),
            ("append_separator", OptStr),
            ("ignore_missing", Bool),
        ],
        "grok" => &[
            ("field", ReqStr),
            ("patterns", ReqList),
            ("trace_match", Bool),
            ("ignore_missing", Bool),
            ("capture_all_matches", Bool),
            ("pattern_definitions", OptMap),
        ],
        "date" => &[
            ("field", ReqStr),
            ("target_field", OptStr),
            ("timezone", OptStr),
            ("locale", OptStr),
            ("formats", ReqList),
            ("output_format", OptStr),
        ],
        "date_index_name" => &[
            ("locale", OptStr),
            ("timezone", OptStr),
            ("date_formats", OptList),
            ("field", ReqStr),
            ("index_name_prefix", OptStr),
            ("date_rounding", ReqStr),
            ("index_name_format", OptStr),
        ],
        "json" => &[
            ("field", ReqStr),
            ("target_field", OptStr),
            ("add_to_root", Bool),
        ],
        "dot_expander" => &[("field", ReqStr), ("path", OptStr)],
        "drop" => &[],
        "fail" => &[("message", ReqStr)],
        "foreach" => &[
            ("field", ReqStr),
            ("processor", ReqAny),
            ("ignore_missing", Bool),
        ],
        "pipeline" => &[("name", ReqStr)],
        "script" => &[
            ("source", OptStr),
            ("id", OptStr),
            ("lang", OptStr),
            ("params", OptMap),
            ("options", OptMap),
        ],
        "sort" => &[
            ("field", ReqStr),
            ("target_field", OptStr),
            ("order", OptStr),
        ],
        "csv" => &[
            ("field", ReqStr),
            ("quote", OptStr),
            ("separator", OptStr),
            ("trim", Bool),
            ("empty_value", OptAny),
            ("ignore_missing", Bool),
            ("target_fields", ReqList),
        ],
        "copy" => &[
            ("source_field", ReqStr),
            ("target_field", ReqStr),
            ("ignore_missing", Bool),
            ("remove_source", Bool),
            ("override_target", Bool),
        ],
        "remove_by_pattern" => &[("field_pattern", OptAny), ("exclude_field_pattern", OptAny)],
        "community_id" => &[
            ("source_ip_field", ReqStr),
            ("source_port_field", OptStr),
            ("destination_ip_field", ReqStr),
            ("destination_port_field", OptStr),
            ("iana_protocol_number_field", OptStr),
            ("protocol_field", OptStr),
            ("icmp_type_field", OptStr),
            ("icmp_code_field", OptStr),
            ("seed", OptInt),
            ("target_field", OptStr),
            ("ignore_missing", Bool),
        ],
        "fingerprint" => &[
            ("fields", OptList),
            ("exclude_fields", OptList),
            ("target_field", OptStr),
            ("hash_method", OptStr),
            ("ignore_missing", Bool),
        ],
        "hierarchical_routing" => &[
            ("path_field", ReqStr),
            ("anchor_depth", OptInt),
            ("path_separator", OptStr),
            ("ignore_missing", Bool),
            ("override_existing", Bool),
        ],
        "acl_routing" => &[
            ("acl_field", ReqStr),
            ("target_field", OptStr),
            ("ignore_missing", Bool),
            ("override_existing", Bool),
        ],
        "temporal_routing" => &[
            ("timestamp_field", ReqStr),
            ("granularity", ReqStr),
            ("format", OptStr),
            ("ignore_missing", Bool),
            ("override_existing", Bool),
            ("hash_bucket", Bool),
        ],
        "geoip" => &[
            ("field", ReqStr),
            ("target_field", OptStr),
            ("database_file", OptStr),
            ("properties", OptList),
            ("ignore_missing", Bool),
            ("first_only", Bool),
        ],
        "user_agent" => &[
            ("field", ReqStr),
            ("target_field", OptStr),
            ("regex_file", OptStr),
            ("properties", OptList),
            ("ignore_missing", Bool),
            ("ecs", Bool),
        ],
        _ => return None,
    })
}

pub fn java_type_name(val: &IngestValue) -> &'static str {
    match val {
        IngestValue::Null => "null",
        IngestValue::Bool(_) => "java.lang.Boolean",
        IngestValue::Int(i) if i32::try_from(*i).is_ok() => "java.lang.Integer",
        IngestValue::Int(_) => "java.lang.Long",
        IngestValue::Float(_) => "java.lang.Double",
        IngestValue::Str(_) => "java.lang.String",
        IngestValue::Array(_) => "java.util.ArrayList",
        IngestValue::Object(_) => "java.util.LinkedHashMap",
    }
}

/// Checks the properties of a processor against its schema; leftovers are errors like in
/// OpenSearch (`processor [x] doesn't support one or more provided configuration parameters`).
pub fn check_params(
    kind: &str,
    tag: Option<&str>,
    params: &BTreeMap<String, IngestValue>,
) -> Result<(), ConfigError> {
    let Some(schema) = schema(kind) else {
        return Ok(());
    };
    for (key, spec) in schema {
        let val = params.get(*key);
        let missing = || ConfigError::property(kind, tag, key, "required property is missing");
        let wrong = |what: &str, v: &IngestValue| {
            ConfigError::property(
                kind,
                tag,
                key,
                format!("property isn't {what}, but of type [{}]", java_type_name(v)),
            )
        };
        match (spec, val) {
            (ReqStr, None | Some(IngestValue::Null))
            | (ReqAny | ReqList, None | Some(IngestValue::Null)) => return Err(missing()),
            (ReqStr | OptStr, Some(v)) if !matches!(v, IngestValue::Str(_) | IngestValue::Null) => {
                return Err(wrong("a string", v));
            }
            (Bool, Some(v)) if !matches!(v, IngestValue::Bool(_) | IngestValue::Null) => {
                return Err(wrong("a boolean", v));
            }
            (OptInt, Some(v)) if !matches!(v, IngestValue::Int(_) | IngestValue::Null) => {
                return Err(wrong("an integer", v));
            }
            (ReqList | OptList, Some(v))
                if !matches!(v, IngestValue::Array(_) | IngestValue::Null) =>
            {
                return Err(wrong("a list", v));
            }
            (OptMap, Some(v)) if !matches!(v, IngestValue::Object(_) | IngestValue::Null) => {
                return Err(wrong("a map", v));
            }
            _ => {}
        }
    }
    let unknown: Vec<&str> = params
        .keys()
        .map(String::as_str)
        .filter(|k| !COMMON_KEYS.contains(k) && !schema.iter().any(|(name, _)| name == k))
        .collect();
    if !unknown.is_empty() {
        return Err(ConfigError::processor(
            kind,
            tag,
            format!(
                "processor [{kind}] doesn't support one or more provided configuration parameters [{}]",
                unknown.join(", ")
            ),
        ));
    }
    Ok(())
}
