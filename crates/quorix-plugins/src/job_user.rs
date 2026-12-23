//! The user who created or last changed a policy of index state management or snapshot
//! management. Every action of the job runs with the rights of that user.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{Principal, SecurityContext, Tenant};
use serde_json::{Value, json};

/// A user as the plugins of OpenSearch store it: name, backend roles, roles and attributes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct JobUser {
    /// Name of the user.
    pub name: String,
    /// Backend roles of the user.
    pub backend_roles: Vec<String>,
    /// Security roles of the user.
    pub roles: Vec<String>,
    /// Attributes of the user.
    pub attributes: BTreeMap<String, String>,
}

impl JobUser {
    /// The user behind `sec`; `None` for a request without a user (security off, internal work).
    #[must_use]
    pub fn of(sec: &SecurityContext) -> Option<Self> {
        let principal = &sec.principal;
        (!principal.username.is_empty()).then(|| Self {
            name: principal.username.clone(),
            backend_roles: principal.backend_roles.clone(),
            roles: principal.roles.clone(),
            attributes: principal.attributes.clone(),
        })
    }

    /// The identity of the user as a context without permissions; the node adds them.
    #[must_use]
    pub fn to_security(&self) -> SecurityContext {
        let mut principal = Principal::new(self.name.clone())
            .with_roles(self.roles.clone())
            .with_backend_roles(self.backend_roles.clone());
        principal.attributes.clone_from(&self.attributes);
        SecurityContext::new(principal, Tenant::Global, 0)
    }

    /// The stored form.
    #[must_use]
    pub fn to_value(&self) -> Value {
        json!({
            "name": self.name,
            "backend_roles": self.backend_roles,
            "roles": self.roles,
            "attributes": self.attributes,
        })
    }

    /// Reads the stored form; `None` when it holds no user.
    #[must_use]
    pub fn from_value(value: &Value) -> Option<Self> {
        let name = value.get("name")?.as_str()?.to_owned();
        let list = |key: &str| -> Vec<String> {
            value
                .get(key)
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|item| item.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default()
        };
        let attributes = value
            .get("attributes")
            .and_then(Value::as_object)
            .map(|map| {
                map.iter()
                    .filter_map(|(key, item)| Some((key.clone(), item.as_str()?.to_owned())))
                    .collect()
            })
            .unwrap_or_default();
        Some(Self {
            name,
            backend_roles: list("backend_roles"),
            roles: list("roles"),
            attributes,
        })
    }

    /// The stored form as text.
    #[must_use]
    pub fn to_text(&self) -> String {
        self.to_value().to_string()
    }

    /// Reads the stored text; `None` when it holds no user.
    #[must_use]
    pub fn from_text(text: &str) -> Option<Self> {
        Self::from_value(&serde_json::from_str(text).ok()?)
    }
}

thread_local! {
    static ACTING: RefCell<Option<Arc<JobUser>>> = const { RefCell::new(None) };
}

/// The user the job on this thread acts for; `None` for work without a user.
#[must_use]
pub fn acting_user() -> Option<Arc<JobUser>> {
    ACTING.with(|acting| acting.borrow().clone())
}

/// Puts the user back that acted before when it is dropped.
#[derive(Debug)]
pub struct ActingGuard {
    before: Option<Arc<JobUser>>,
}

impl Drop for ActingGuard {
    fn drop(&mut self) {
        ACTING.with(|acting| *acting.borrow_mut() = self.before.take());
    }
}

/// Makes `user` the acting user of this thread until the guard is dropped.
#[must_use]
pub fn act_as(user: Option<&JobUser>) -> ActingGuard {
    let next = user.cloned().map(Arc::new);
    let before = ACTING.with(|acting| acting.replace(next));
    ActingGuard { before }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stored_form_round_trips() {
        let mut user = JobUser {
            name: "ann".to_owned(),
            backend_roles: vec!["ops".to_owned()],
            roles: vec!["reader".to_owned()],
            attributes: BTreeMap::new(),
        };
        user.attributes.insert("dept".to_owned(), "x".to_owned());
        assert_eq!(JobUser::from_text(&user.to_text()), Some(user));
        assert_eq!(JobUser::from_text("{}"), None);
    }

    #[test]
    fn the_acting_user_is_restored() {
        let ann = JobUser {
            name: "ann".to_owned(),
            ..JobUser::default()
        };
        assert!(acting_user().is_none());
        {
            let _outer = act_as(Some(&ann));
            assert_eq!(
                acting_user().map(|u| u.name.clone()),
                Some("ann".to_owned())
            );
            {
                let _inner = act_as(None);
                assert!(acting_user().is_none());
            }
            assert!(acting_user().is_some());
        }
        assert!(acting_user().is_none());
    }
}
