//! Reading and printing dates: the ISO forms, the named OpenSearch formats and Java date
//! patterns. Mappings, queries and scripts share it.

#![deny(unsafe_code)]

pub mod date;
pub mod date_format_check;
pub mod date_pattern;

pub use date::{civil_from_days, days_from_civil, days_in_month, is_leap_year};
pub use date_pattern::{
    DateFields, PatternValue, Unread, print_date_pattern, read_date_pattern,
    unknown_date_pattern_letter,
};
