//! Explanation of a hit that a `rescore` clause scored again.

use crate::request::{RescoreClause, RescoreMode};
use crate::response::ScoreExplanation;
use crate::sort::RescoreStep;

fn leaf(value: f32, description: &str) -> ScoreExplanation {
    ScoreExplanation {
        value,
        description: description.to_owned(),
        details: Vec::new(),
    }
}

fn product(value: f32, inner: ScoreExplanation, weight: f32, name: &str) -> ScoreExplanation {
    ScoreExplanation {
        value,
        description: "product of:".to_owned(),
        details: vec![inner, leaf(weight, name)],
    }
}

fn mode_name(mode: RescoreMode) -> &'static str {
    match mode {
        RescoreMode::Total => "total",
        RescoreMode::Multiply => "multiply",
        RescoreMode::Avg => "avg",
        RescoreMode::Max => "max",
        RescoreMode::Min => "min",
    }
}

/// Wraps `source`, the explanation of the score before `clause`, the way the rescorer explains
/// its own result; `second` explains the rescore query for a document of the window it matched.
pub(crate) fn wrap(
    source: ScoreExplanation,
    clause: &RescoreClause,
    step: &RescoreStep,
    second: Option<ScoreExplanation>,
) -> ScoreExplanation {
    let primary = product(
        source.value * clause.query_weight,
        source,
        clause.query_weight,
        "primaryWeight",
    );
    let Some(second) = second.filter(|_| step.in_window) else {
        return primary;
    };
    let secondary = product(
        second.value * clause.rescore_query_weight,
        second,
        clause.rescore_query_weight,
        "secondaryWeight",
    );
    let value = clause.combine(step.first, step.second);
    ScoreExplanation {
        value,
        description: format!("{} of:", mode_name(clause.score_mode)),
        details: vec![primary, secondary],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_query::Query;

    fn clause() -> RescoreClause {
        RescoreClause {
            window_size: 2,
            query: Query::match_all(),
            query_weight: 5.0,
            rescore_query_weight: 10.0,
            score_mode: RescoreMode::Total,
        }
    }

    #[test]
    fn rescored_hit_adds_both_weighted_scores() {
        let step = RescoreStep {
            first: 1.0,
            in_window: true,
            second: Some(1.0),
        };
        let out = wrap(
            leaf(1.0, "first"),
            &clause(),
            &step,
            Some(leaf(1.0, "second")),
        );
        assert_eq!(out.value, 15.0);
        assert_eq!(out.description, "total of:");
        assert_eq!(out.details.len(), 2);
    }

    #[test]
    fn hit_outside_the_window_keeps_the_weighted_first_score() {
        let step = RescoreStep {
            first: 1.0,
            in_window: false,
            second: None,
        };
        let out = wrap(leaf(1.0, "first"), &clause(), &step, None);
        assert_eq!(out.value, 5.0);
        assert_eq!(out.description, "product of:");
    }
}
