//! What a template must hold before it is stored: settings, mappings and alias names from which an
//! index can be created. Templates that are stored already are not looked at again.

use std::collections::BTreeMap;

use quorix_common::{
    AliasDefinition, CausedBy, ComponentTemplate, IndexMapping, IndexSettings, IndexTemplate,
    LegacyIndexTemplate, QuorixError, QuorixResult,
};
use serde_json::Value;

use crate::engine::SingleNodeEngine;

/// Refuses the keys of a component template and of its `template` that do not exist.
pub(crate) fn check_component_keys(body: &serde_json::Map<String, Value>) -> QuorixResult<()> {
    if let Some(key) = body
        .keys()
        .find(|key| !matches!(key.as_str(), "template" | "version" | "_meta"))
    {
        return Err(unfit_content(
            format!("[component_template] unknown field [{key}]"),
            None,
        ));
    }
    check_template_keys(body.get("template"), "component_template")
}

/// Refuses the keys of a `template` object that do not exist.
pub(crate) fn check_template_keys(template: Option<&Value>, owner: &str) -> QuorixResult<()> {
    let Some(Value::Object(template)) = template else {
        return Ok(());
    };
    let known = ["settings", "mappings", "aliases"];
    match template.keys().find(|key| !known.contains(&key.as_str())) {
        None => Ok(()),
        Some(key) => Err(unfit_content(
            format!("[{owner}] failed to parse field [template]"),
            Some(CausedBy::new(
                "x_content_parse_exception",
                format!("[template] unknown field [{key}]"),
            )),
        )),
    }
}

fn unfit_content(reason: String, cause: Option<CausedBy>) -> QuorixError {
    QuorixError::Parsing {
        reason: format!("{}{reason}", crate::sax::parser::XCONTENT_PARSE_PREFIX),
        line: None,
        col: None,
        caused_by: cause.map(Box::new),
    }
}

fn cause_of(error: &QuorixError) -> CausedBy {
    let body = error.to_envelope().error;
    let mut cause = CausedBy::new(body.error_type, body.reason);
    cause.caused_by = body.caused_by;
    cause
}

fn check_alias_names(aliases: &BTreeMap<String, AliasDefinition>) -> QuorixResult<()> {
    aliases
        .keys()
        .try_for_each(|alias| quorix_common::validate_alias_name(alias))
}

/// The body of an index that has only these settings and mappings.
fn index_body(settings: Option<&str>, mappings: Option<&str>) -> Vec<u8> {
    format!(
        "{{\"settings\":{},\"mappings\":{}}}",
        settings.unwrap_or("{}"),
        mappings.unwrap_or("{}")
    )
    .into_bytes()
}

/// Refuses analysis components that only an index or template of an earlier version may have.
pub(crate) fn check_analysis(settings: &IndexSettings) -> QuorixResult<()> {
    match settings
        .extra
        .get("__quorix_analysis")
        .map(|raw| serde_json::from_str(raw))
    {
        Some(Ok(analysis)) => quorix_analysis::check_new_analysis(&analysis),
        _ => Ok(()),
    }
}

impl SingleNodeEngine {
    pub(crate) fn check_component_template(
        &self,
        template: &ComponentTemplate,
    ) -> QuorixResult<()> {
        let parts = &template.template;
        check_alias_names(&parts.aliases)?;
        let body = index_body(
            parts.settings_json.as_deref(),
            parts.mappings_json.as_deref(),
        );
        self.read_index_body(&body).map(|_| ())
    }

    pub(crate) fn check_legacy_template(&self, template: &LegacyIndexTemplate) -> QuorixResult<()> {
        check_alias_names(&template.aliases)?;
        let body = index_body(
            template.settings_json.as_deref(),
            template.mappings_json.as_deref(),
        );
        self.read_index_body(&body).map(|_| ())
    }

    /// Checks the alias names and settings of a composable template and what it makes together with
    /// its components. `body` is that of an index that the template applies to.
    pub(crate) fn check_composed_template(
        &self,
        template: &IndexTemplate,
        body: &[u8],
    ) -> QuorixResult<(IndexMapping, IndexSettings)> {
        check_alias_names(&template.template.aliases)?;
        let settings = self.read_index_settings(body).map_err(|cause| match cause {
            QuorixError::IllegalArgument { reason } => {
                let name = &template.name;
                // The cause behind a value that is no number is not part of this text.
                let reason = reason.split(": For input string").next().unwrap_or("").to_owned();
                QuorixError::Typed {
                    status: 400,
                    error_type: "invalid_index_template_exception".to_owned(),
                    reason: format!(
                        "index_template [{name}] invalid, cause [Validation Failed: 1: {reason};]"
                    ),
                    caused_by: None,
                }
            }
            other => other,
        })?;
        let mapping = self.read_index_mapping(body, &settings).map_err(|cause| {
            let name = &template.name;
            QuorixError::Typed {
                status: 400,
                error_type: "illegal_argument_exception".to_owned(),
                reason: format!(
                    "composable template [{name}] template after composition is invalid"
                ),
                caused_by: Some(Box::new(
                    CausedBy::new(
                        "illegal_argument_exception",
                        format!("invalid composite mappings for [{name}]"),
                    )
                    .with_cause(cause_of(&cause)),
                )),
            }
        })?;
        Ok((mapping, settings))
    }

    fn read_index_body(&self, body: &[u8]) -> QuorixResult<(IndexMapping, IndexSettings)> {
        let settings = self.read_index_settings(body)?;
        let mapping = self.read_index_mapping(body, &settings)?;
        Ok((mapping, settings))
    }

    fn read_index_mapping(
        &self,
        body: &[u8],
        settings: &IndexSettings,
    ) -> QuorixResult<IndexMapping> {
        let check = || {
            check_analysis(settings)?;
            let mapping = quorix_index::parse_create_index_mapping("template", body)?;
            let registry = self.build_index_analyzer_registry(&settings.extra)?;
            self.validate_mapping_analyzers("template", &mapping, &registry)?;
            Ok(mapping)
        };
        // No index exists yet that the error could name.
        check().map_err(|err| match err {
            QuorixError::MapperParsing {
                reason, caused_by, ..
            } => QuorixError::MapperParsing {
                reason,
                index: None,
                caused_by,
            },
            other => other,
        })
    }
}
