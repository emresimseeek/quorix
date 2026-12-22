//! Painless stdlib collections (`List`, `Map`, `Set`), `Arrays`/`Collections`
//! helpers, and bounded `Stream` pipelines over arena-backed [`DefValue`]s.

#![deny(unsafe_code)]

use std::cmp::Ordering;

use crate::arena::ScriptArena;
use crate::runtime_error::ScriptError;
use crate::stdlib_math::compare_f64;
use crate::value::{DefValue, ValueTag};

/// Default maximum number of source-evaluation steps performed by a [`Stream`].
pub const DEFAULT_STREAM_STEP_BUDGET: usize = 10_000;
/// Default maximum number of elements a [`Stream`] may materialize.
pub const DEFAULT_STREAM_ELEMENT_BUDGET: usize = 10_000;

fn illegal_state(message: impl Into<String>) -> ScriptError {
    ScriptError::IllegalStateMessage(message.into())
}

fn check_mutable(unmodifiable: bool, operation: &str) -> Result<(), ScriptError> {
    if unmodifiable {
        Err(illegal_state(format!(
            "Cannot invoke \"{operation}\" on an unmodifiable collection"
        )))
    } else {
        Ok(())
    }
}

/// Compares two [`DefValue`]s using Java/Painless ordering semantics.
///
/// Numeric values compare by numeric value (NaN is greatest, `-0.0 < +0.0`),
/// dates compare by epoch payload, strings compare lexicographically via the
/// owning [`ScriptArena`], and booleans compare `false < true`.
pub fn compare_def_values(
    left: &DefValue,
    right: &DefValue,
    arena: &ScriptArena,
) -> Result<Ordering, ScriptError> {
    match (left.tag(), right.tag()) {
        (ValueTag::Null, ValueTag::Null) => Ok(Ordering::Equal),
        (ValueTag::Null, _) => Ok(Ordering::Less),
        (_, ValueTag::Null) => Ok(Ordering::Greater),
        (
            ValueTag::I32 | ValueTag::I64 | ValueTag::F64,
            ValueTag::I32 | ValueTag::I64 | ValueTag::F64,
        ) => {
            let a = def_value_to_f64(left)?;
            let b = def_value_to_f64(right)?;
            Ok(compare_f64(a, b).cmp(&0))
        }
        (ValueTag::Date, ValueTag::Date) => Ok(left.payload.cmp(&right.payload)),
        (ValueTag::Bool, ValueTag::Bool) => {
            let a = left.as_bool().ok_or(ScriptError::TypeError)?;
            let b = right.as_bool().ok_or(ScriptError::TypeError)?;
            Ok(a.cmp(&b))
        }
        (ValueTag::Str, ValueTag::Str) => {
            let left_handle = left.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            let right_handle = right.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            let a = arena
                .get_str(left_handle)
                .ok_or(ScriptError::IllegalState)?;
            let b = arena
                .get_str(right_handle)
                .ok_or(ScriptError::IllegalState)?;
            Ok(a.cmp(b))
        }
        _ => Err(ScriptError::TypeError),
    }
}

/// Converts a numeric (or date-millis) [`DefValue`] into `f64`.
pub fn def_value_to_f64(value: &DefValue) -> Result<f64, ScriptError> {
    match value.tag() {
        ValueTag::I32 => value
            .as_i32()
            .map(f64::from)
            .ok_or(ScriptError::IllegalState),
        ValueTag::I64 => value
            .as_i64()
            .map(|v| v as f64)
            .ok_or(ScriptError::IllegalState),
        ValueTag::F64 => value.as_f64().ok_or(ScriptError::IllegalState),
        ValueTag::Date => Ok(value.payload as f64),
        _ => Err(ScriptError::TypeError),
    }
}

/// Stable merge sort that propagates comparator errors cleanly.
fn merge_sort(
    values: &mut [DefValue],
    arena: &ScriptArena,
    comparator: &mut dyn FnMut(&DefValue, &DefValue) -> Result<Ordering, ScriptError>,
) -> Result<(), ScriptError> {
    let len = values.len();
    if len <= 1 {
        return Ok(());
    }
    let mid = len / 2;
    merge_sort(&mut values[..mid], arena, comparator)?;
    merge_sort(&mut values[mid..], arena, comparator)?;
    let mut merged = Vec::with_capacity(len);
    let (left, right) = values.split_at(mid);
    let mut i = 0usize;
    let mut j = 0usize;
    while i < left.len() && j < right.len() {
        let ordering = comparator(&left[i], &right[j])?;
        if ordering == Ordering::Greater {
            merged.push(right[j]);
            j += 1;
        } else {
            merged.push(left[i]);
            i += 1;
        }
    }
    merged.extend_from_slice(&left[i..]);
    merged.extend_from_slice(&right[j..]);
    let _ = arena;
    values.copy_from_slice(&merged);
    Ok(())
}

// ---------------------------------------------------------------------------
// PainlessList
// ---------------------------------------------------------------------------

/// Painless `List` / `ArrayList` runtime implementation.
#[derive(Debug, Clone)]
pub struct PainlessList {
    items: Vec<DefValue>,
    unmodifiable: bool,
}

impl Default for PainlessList {
    fn default() -> Self {
        Self::new()
    }
}

impl PainlessList {
    /// Creates an empty mutable list.
    #[must_use]
    pub fn new() -> Self {
        Self {
            items: Vec::new(),
            unmodifiable: false,
        }
    }

    /// Creates a mutable list from an iterator of values.
    #[must_use]
    pub fn from_items(items: impl IntoIterator<Item = DefValue>) -> Self {
        Self {
            items: items.into_iter().collect(),
            unmodifiable: false,
        }
    }

    /// Materializes an arena-backed `List` [`DefValue`] into a [`PainlessList`].
    pub fn from_arena(arena: &ScriptArena, list: DefValue) -> Result<Self, ScriptError> {
        if list.tag() != ValueTag::List {
            return Err(ScriptError::TypeError);
        }
        let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        let len = arena.list_len(handle).ok_or(ScriptError::IllegalState)?;
        let mut items = Vec::with_capacity(len as usize);
        for index in 0..len {
            items.push(
                arena
                    .list_get(handle, index)
                    .ok_or(ScriptError::IllegalState)?,
            );
        }
        Ok(Self::from_items(items))
    }

    /// Allocates an arena-backed `List` copy of this list.
    pub fn to_arena(&self, arena: &mut ScriptArena) -> Result<DefValue, ScriptError> {
        let list = arena.alloc_list()?;
        let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        for item in &self.items {
            arena.list_push(handle, *item)?;
        }
        Ok(list)
    }

    /// Returns a view of the backing values.
    #[must_use]
    pub fn as_slice(&self) -> &[DefValue] {
        &self.items
    }

    /// Consumes the list and returns its backing vector.
    #[must_use]
    pub fn into_items(self) -> Vec<DefValue> {
        self.items
    }

    /// Returns the number of elements (`List.size()`).
    #[must_use]
    pub fn size(&self) -> usize {
        self.items.len()
    }

    /// Alias for [`PainlessList::size`].
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Java `List.isEmpty()`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Returns `true` when this list is an unmodifiable view.
    #[must_use]
    pub const fn is_unmodifiable(&self) -> bool {
        self.unmodifiable
    }

    /// Returns an iterator over copied [`DefValue`]s.
    pub fn iter(&self) -> impl Iterator<Item = DefValue> + '_ {
        self.items.iter().copied()
    }

    /// Java `List.get(int)` with bounds checking.
    pub fn get(&self, index: usize) -> Result<DefValue, ScriptError> {
        self.items
            .get(index)
            .copied()
            .ok_or(ScriptError::IndexOutOfBounds)
    }

    /// Java `List.set(int, E)` returning the previous value.
    pub fn set(&mut self, index: usize, value: DefValue) -> Result<DefValue, ScriptError> {
        check_mutable(self.unmodifiable, "set")?;
        let slot = self
            .items
            .get_mut(index)
            .ok_or(ScriptError::IndexOutOfBounds)?;
        let previous = *slot;
        *slot = value;
        Ok(previous)
    }

    /// Java `List.add(E)`.
    pub fn add(&mut self, value: DefValue) -> Result<bool, ScriptError> {
        check_mutable(self.unmodifiable, "add")?;
        self.items.push(value);
        Ok(true)
    }

    /// Java `List.add(int, E)`.
    pub fn add_at(&mut self, index: usize, value: DefValue) -> Result<(), ScriptError> {
        check_mutable(self.unmodifiable, "add")?;
        if index > self.items.len() {
            return Err(ScriptError::IndexOutOfBounds);
        }
        self.items.insert(index, value);
        Ok(())
    }

    /// Java `List.remove(int)` returning the removed value.
    pub fn remove(&mut self, index: usize) -> Result<DefValue, ScriptError> {
        check_mutable(self.unmodifiable, "remove")?;
        if index >= self.items.len() {
            return Err(ScriptError::IndexOutOfBounds);
        }
        Ok(self.items.remove(index))
    }

    /// Removes the first structural match, returning `true` when removed.
    pub fn remove_value(
        &mut self,
        value: &DefValue,
        arena: &ScriptArena,
    ) -> Result<bool, ScriptError> {
        check_mutable(self.unmodifiable, "remove")?;
        if let Some(index) = self.index_of(value, arena) {
            self.items.remove(index);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Java `List.clear()`.
    pub fn clear(&mut self) -> Result<(), ScriptError> {
        check_mutable(self.unmodifiable, "clear")?;
        self.items.clear();
        Ok(())
    }

    /// Java `List.contains(Object)` using structural equality.
    #[must_use]
    pub fn contains(&self, value: &DefValue, arena: &ScriptArena) -> bool {
        self.items
            .iter()
            .any(|item| item.structural_eq(value, arena))
    }

    /// Java `List.indexOf(Object)`, returning `-1` when absent.
    #[must_use]
    pub fn index_of(&self, value: &DefValue, arena: &ScriptArena) -> Option<usize> {
        self.items
            .iter()
            .position(|item| item.structural_eq(value, arena))
    }

    /// Java `List.lastIndexOf(Object)`, returning `-1` when absent.
    #[must_use]
    pub fn last_index_of(&self, value: &DefValue, arena: &ScriptArena) -> Option<usize> {
        self.items
            .iter()
            .rposition(|item| item.structural_eq(value, arena))
    }

    /// Java `List.subList(int, int)` (returns a copy view of the range).
    pub fn sub_list(&self, from: usize, to: usize) -> Result<Self, ScriptError> {
        if from > to || to > self.items.len() {
            return Err(ScriptError::IndexOutOfBounds);
        }
        Ok(Self::from_items(self.items[from..to].iter().copied()))
    }

    /// Java `List.sort(Comparator)` using the default Painless value order.
    pub fn sort(&mut self, arena: &ScriptArena) -> Result<(), ScriptError> {
        check_mutable(self.unmodifiable, "sort")?;
        merge_sort(&mut self.items, arena, &mut |a, b| {
            compare_def_values(a, b, arena)
        })
    }

    /// Sorts using a caller-supplied comparator.
    pub fn sort_by(
        &mut self,
        arena: &ScriptArena,
        mut comparator: impl FnMut(&DefValue, &DefValue) -> Result<Ordering, ScriptError>,
    ) -> Result<(), ScriptError> {
        check_mutable(self.unmodifiable, "sort")?;
        merge_sort(&mut self.items, arena, &mut comparator)
    }

    /// Reverses the list in place.
    pub fn reverse(&mut self) -> Result<(), ScriptError> {
        check_mutable(self.unmodifiable, "reverse")?;
        self.items.reverse();
        Ok(())
    }

    /// Returns a mutable slice of the backing values.
    pub fn as_mut_slice(&mut self) -> Result<&mut [DefValue], ScriptError> {
        check_mutable(self.unmodifiable, "as_mut_slice")?;
        Ok(&mut self.items)
    }

    /// Converts this list into a bounded [`Stream`].
    #[must_use]
    pub fn stream(&self) -> Stream {
        Stream::from_values(self.items.iter().copied())
    }
}

/// Java `Arrays` static helper namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arrays;

impl Arrays {
    /// Java `Arrays.asList(...)`.
    #[must_use]
    pub fn as_list(values: &[DefValue]) -> PainlessList {
        PainlessList::from_items(values.iter().copied())
    }

    /// Java `Arrays.sort(array)` using default value ordering.
    pub fn sort(values: &mut [DefValue], arena: &ScriptArena) -> Result<(), ScriptError> {
        merge_sort(values, arena, &mut |a, b| compare_def_values(a, b, arena))
    }

    /// Java `Arrays.sort(array, comparator)`.
    pub fn sort_by(
        values: &mut [DefValue],
        arena: &ScriptArena,
        mut comparator: impl FnMut(&DefValue, &DefValue) -> Result<Ordering, ScriptError>,
    ) -> Result<(), ScriptError> {
        merge_sort(values, arena, &mut comparator)
    }

    /// Java `Arrays.binarySearch(array, key)` returning a negative insertion
    /// point (`-(insertion_point + 1)`) when absent.
    pub fn binary_search(
        values: &[DefValue],
        key: &DefValue,
        arena: &ScriptArena,
    ) -> Result<i32, ScriptError> {
        let mut low = 0usize;
        let mut high = values.len();
        while low < high {
            let mid = low + (high - low) / 2;
            match compare_def_values(&values[mid], key, arena)? {
                Ordering::Less => low = mid + 1,
                Ordering::Greater => high = mid,
                Ordering::Equal => {
                    return i32::try_from(mid).map_err(|_| ScriptError::IllegalState);
                }
            }
        }
        i32::try_from(low)
            .map(|index| -(index + 1))
            .map_err(|_| ScriptError::IllegalState)
    }

    /// Java `Arrays.equals(a, b)`.
    #[must_use]
    pub fn equals(left: &[DefValue], right: &[DefValue], arena: &ScriptArena) -> bool {
        left.len() == right.len()
            && left
                .iter()
                .zip(right)
                .all(|(a, b)| a.structural_eq(b, arena))
    }

    /// Java `Arrays.copyOf(array, length)` with null padding/truncation.
    #[must_use]
    pub fn copy_of(values: &[DefValue], length: usize) -> Vec<DefValue> {
        let mut out = vec![DefValue::null(); length];
        let copy_len = values.len().min(length);
        out[..copy_len].copy_from_slice(&values[..copy_len]);
        out
    }

    /// Java `Arrays.copyOfRange(array, from, to)`.
    pub fn copy_of_range(
        values: &[DefValue],
        from: usize,
        to: usize,
    ) -> Result<Vec<DefValue>, ScriptError> {
        if from > to {
            return Err(ScriptError::IllegalArgument);
        }
        let mut out = vec![DefValue::null(); to - from];
        let available_end = values.len().min(to);
        if from < available_end {
            out[..available_end - from].copy_from_slice(&values[from..available_end]);
        }
        Ok(out)
    }

    /// Java `Arrays.fill(array, value)`.
    pub fn fill(values: &mut [DefValue], value: DefValue) {
        values.fill(value);
    }

    /// Java `Arrays.fill(array, from, to, value)`.
    pub fn fill_range(
        values: &mut [DefValue],
        from: usize,
        to: usize,
        value: DefValue,
    ) -> Result<(), ScriptError> {
        if from > to || to > values.len() {
            return Err(ScriptError::IndexOutOfBounds);
        }
        values[from..to].fill(value);
        Ok(())
    }

    /// Java `Arrays.stream(array)`.
    #[must_use]
    pub fn stream(values: &[DefValue]) -> Stream {
        Stream::from_values(values.iter().copied())
    }
}

// ---------------------------------------------------------------------------
// PainlessSet
// ---------------------------------------------------------------------------

/// Painless `Set` / `HashSet` runtime implementation preserving insertion order.
#[derive(Debug, Clone, Default)]
pub struct PainlessSet {
    items: Vec<DefValue>,
    unmodifiable: bool,
}

impl PainlessSet {
    /// Creates an empty mutable set.
    #[must_use]
    pub fn new() -> Self {
        Self {
            items: Vec::new(),
            unmodifiable: false,
        }
    }

    /// Creates a mutable set from an iterator, deduplicating structurally.
    pub fn from_items(
        items: impl IntoIterator<Item = DefValue>,
        arena: &ScriptArena,
    ) -> Result<Self, ScriptError> {
        let mut set = Self::new();
        for item in items {
            set.add(item, arena)?;
        }
        Ok(set)
    }

    /// Returns the number of elements.
    #[must_use]
    pub fn size(&self) -> usize {
        self.items.len()
    }

    /// Alias for [`PainlessSet::size`].
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Returns `true` when this set is an unmodifiable view.
    #[must_use]
    pub const fn is_unmodifiable(&self) -> bool {
        self.unmodifiable
    }

    /// Returns an iterator over copied [`DefValue`]s.
    pub fn iter(&self) -> impl Iterator<Item = DefValue> + '_ {
        self.items.iter().copied()
    }

    /// Returns a borrowed slice of the backing values.
    #[must_use]
    pub fn as_slice(&self) -> &[DefValue] {
        &self.items
    }

    /// Java `Set.add(E)` returning `true` if the element was newly inserted.
    pub fn add(&mut self, value: DefValue, arena: &ScriptArena) -> Result<bool, ScriptError> {
        check_mutable(self.unmodifiable, "add")?;
        if self.contains(&value, arena) {
            return Ok(false);
        }
        self.items.push(value);
        Ok(true)
    }

    /// Java `Set.contains(Object)`.
    #[must_use]
    pub fn contains(&self, value: &DefValue, arena: &ScriptArena) -> bool {
        self.items
            .iter()
            .any(|item| item.structural_eq(value, arena))
    }

    /// Java `Set.remove(Object)`.
    pub fn remove(&mut self, value: &DefValue, arena: &ScriptArena) -> Result<bool, ScriptError> {
        check_mutable(self.unmodifiable, "remove")?;
        if let Some(index) = self
            .items
            .iter()
            .position(|item| item.structural_eq(value, arena))
        {
            self.items.remove(index);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Java `Set.clear()`.
    pub fn clear(&mut self) -> Result<(), ScriptError> {
        check_mutable(self.unmodifiable, "clear")?;
        self.items.clear();
        Ok(())
    }

    /// Converts the set into a [`PainlessList`].
    #[must_use]
    pub fn to_list(&self) -> PainlessList {
        PainlessList::from_items(self.items.iter().copied())
    }

    /// Converts the set into a bounded [`Stream`].
    #[must_use]
    pub fn stream(&self) -> Stream {
        Stream::from_values(self.items.iter().copied())
    }
}

// ---------------------------------------------------------------------------
// PainlessMap
// ---------------------------------------------------------------------------

/// Painless `Map` / `HashMap` runtime implementation preserving insertion order.
#[derive(Debug, Clone, Default)]
pub struct PainlessMap {
    entries: Vec<(DefValue, DefValue)>,
    unmodifiable: bool,
}

impl PainlessMap {
    /// Creates an empty mutable map.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            unmodifiable: false,
        }
    }

    /// Creates a mutable map from key/value pairs.
    pub fn from_entries(
        entries: impl IntoIterator<Item = (DefValue, DefValue)>,
        arena: &ScriptArena,
    ) -> Result<Self, ScriptError> {
        let mut map = Self::new();
        for (key, value) in entries {
            map.put(key, value, arena)?;
        }
        Ok(map)
    }

    /// Materializes an arena-backed `Map` [`DefValue`] into a [`PainlessMap`].
    pub fn from_arena(arena: &ScriptArena, map: DefValue) -> Result<Self, ScriptError> {
        if map.tag() != ValueTag::Map {
            return Err(ScriptError::TypeError);
        }
        let handle = map.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        let entries = arena.map_entries(handle).ok_or(ScriptError::IllegalState)?;
        Ok(Self {
            entries,
            unmodifiable: false,
        })
    }

    /// Allocates an arena-backed `Map` copy of this map.
    pub fn to_arena(&self, arena: &mut ScriptArena) -> Result<DefValue, ScriptError> {
        let map = arena.alloc_map()?;
        let handle = map.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        for (key, value) in &self.entries {
            arena.map_insert(handle, *key, *value)?;
        }
        Ok(map)
    }

    /// Returns the number of key/value entries.
    #[must_use]
    pub fn size(&self) -> usize {
        self.entries.len()
    }

    /// Alias for [`PainlessMap::size`].
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the map has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns `true` when this map is an unmodifiable view.
    #[must_use]
    pub const fn is_unmodifiable(&self) -> bool {
        self.unmodifiable
    }

    /// Returns the backing `(key, value)` pairs.
    #[must_use]
    pub fn entries(&self) -> &[(DefValue, DefValue)] {
        &self.entries
    }

    /// Java `Map.get(Object)`.
    #[must_use]
    pub fn get(&self, key: &DefValue, arena: &ScriptArena) -> Option<DefValue> {
        self.entries
            .iter()
            .find(|(entry_key, _)| entry_key.structural_eq(key, arena))
            .map(|(_, value)| *value)
    }

    /// Java `Map.getOrDefault(Object, V)`.
    #[must_use]
    pub fn get_or_default(
        &self,
        key: &DefValue,
        default: DefValue,
        arena: &ScriptArena,
    ) -> DefValue {
        self.get(key, arena).unwrap_or(default)
    }

    /// Java `Map.containsKey(Object)`.
    #[must_use]
    pub fn contains_key(&self, key: &DefValue, arena: &ScriptArena) -> bool {
        self.entries
            .iter()
            .any(|(entry_key, _)| entry_key.structural_eq(key, arena))
    }

    /// Java `Map.containsValue(Object)`.
    #[must_use]
    pub fn contains_value(&self, value: &DefValue, arena: &ScriptArena) -> bool {
        self.entries
            .iter()
            .any(|(_, entry_value)| entry_value.structural_eq(value, arena))
    }

    /// Java `Map.put(K, V)` returning the previous value, if any.
    pub fn put(
        &mut self,
        key: DefValue,
        value: DefValue,
        arena: &ScriptArena,
    ) -> Result<Option<DefValue>, ScriptError> {
        check_mutable(self.unmodifiable, "put")?;
        if let Some((_, existing)) = self
            .entries
            .iter_mut()
            .find(|(entry_key, _)| entry_key.structural_eq(&key, arena))
        {
            let previous = *existing;
            *existing = value;
            return Ok(Some(previous));
        }
        self.entries.push((key, value));
        Ok(None)
    }

    /// Java `Map.putIfAbsent(K, V)`.
    pub fn put_if_absent(
        &mut self,
        key: DefValue,
        value: DefValue,
        arena: &ScriptArena,
    ) -> Result<Option<DefValue>, ScriptError> {
        check_mutable(self.unmodifiable, "putIfAbsent")?;
        if let Some(existing) = self.get(&key, arena) {
            return Ok(Some(existing));
        }
        self.entries.push((key, value));
        Ok(None)
    }

    /// Java `Map.remove(Object)` returning the removed value, if any.
    pub fn remove(
        &mut self,
        key: &DefValue,
        arena: &ScriptArena,
    ) -> Result<Option<DefValue>, ScriptError> {
        check_mutable(self.unmodifiable, "remove")?;
        if let Some(index) = self
            .entries
            .iter()
            .position(|(entry_key, _)| entry_key.structural_eq(key, arena))
        {
            Ok(Some(self.entries.remove(index).1))
        } else {
            Ok(None)
        }
    }

    /// Java `Map.clear()`.
    pub fn clear(&mut self) -> Result<(), ScriptError> {
        check_mutable(self.unmodifiable, "clear")?;
        self.entries.clear();
        Ok(())
    }

    /// Java `Map.keySet()`.
    #[must_use]
    pub fn key_set(&self) -> PainlessSet {
        PainlessSet {
            items: self.entries.iter().map(|(key, _)| *key).collect(),
            unmodifiable: true,
        }
    }

    /// Java `Map.values()`.
    #[must_use]
    pub fn values(&self) -> PainlessList {
        PainlessList {
            items: self.entries.iter().map(|(_, value)| *value).collect(),
            unmodifiable: true,
        }
    }

    /// Java `Map.entrySet()` returning `(key, value)` pairs in insertion order.
    #[must_use]
    pub fn entry_set(&self) -> Vec<(DefValue, DefValue)> {
        self.entries.clone()
    }

    /// Returns a bounded [`Stream`] over the map's values.
    #[must_use]
    pub fn stream_values(&self) -> Stream {
        Stream::from_values(self.entries.iter().map(|(_, value)| *value))
    }
}

/// Java `Collections` static helper namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Collections;

impl Collections {
    /// Java `Collections.emptyList()`.
    #[must_use]
    pub fn empty_list() -> PainlessList {
        PainlessList {
            items: Vec::new(),
            unmodifiable: true,
        }
    }

    /// Java `Collections.emptySet()`.
    #[must_use]
    pub fn empty_set() -> PainlessSet {
        PainlessSet {
            items: Vec::new(),
            unmodifiable: true,
        }
    }

    /// Java `Collections.emptyMap()`.
    #[must_use]
    pub fn empty_map() -> PainlessMap {
        PainlessMap {
            entries: Vec::new(),
            unmodifiable: true,
        }
    }

    /// Java `Collections.singletonList(E)`.
    #[must_use]
    pub fn singleton_list(value: DefValue) -> PainlessList {
        PainlessList {
            items: vec![value],
            unmodifiable: true,
        }
    }

    /// Java `Collections.singletonSet(E)`.
    #[must_use]
    pub fn singleton_set(value: DefValue) -> PainlessSet {
        PainlessSet {
            items: vec![value],
            unmodifiable: true,
        }
    }

    /// Java `Collections.singletonMap(K, V)`.
    #[must_use]
    pub fn singleton_map(key: DefValue, value: DefValue) -> PainlessMap {
        PainlessMap {
            entries: vec![(key, value)],
            unmodifiable: true,
        }
    }

    /// Java `Collections.unmodifiableList(List)`.
    #[must_use]
    pub fn unmodifiable_list(mut list: PainlessList) -> PainlessList {
        list.unmodifiable = true;
        list
    }

    /// Java `Collections.unmodifiableSet(Set)`.
    #[must_use]
    pub fn unmodifiable_set(mut set: PainlessSet) -> PainlessSet {
        set.unmodifiable = true;
        set
    }

    /// Java `Collections.unmodifiableMap(Map)`.
    #[must_use]
    pub fn unmodifiable_map(mut map: PainlessMap) -> PainlessMap {
        map.unmodifiable = true;
        map
    }

    /// Java `Collections.sort(List)`.
    pub fn sort(list: &mut PainlessList, arena: &ScriptArena) -> Result<(), ScriptError> {
        list.sort(arena)
    }

    /// Java `Collections.sort(List, Comparator)`.
    pub fn sort_by(
        list: &mut PainlessList,
        arena: &ScriptArena,
        comparator: impl FnMut(&DefValue, &DefValue) -> Result<Ordering, ScriptError>,
    ) -> Result<(), ScriptError> {
        list.sort_by(arena, comparator)
    }

    /// Java `Collections.reverse(List)`.
    pub fn reverse(list: &mut PainlessList) -> Result<(), ScriptError> {
        list.reverse()
    }

    /// Java `Collections.swap(List, int, int)`.
    pub fn swap(list: &mut PainlessList, i: usize, j: usize) -> Result<(), ScriptError> {
        let slice = list.as_mut_slice()?;
        if i >= slice.len() || j >= slice.len() {
            return Err(ScriptError::IndexOutOfBounds);
        }
        slice.swap(i, j);
        Ok(())
    }

    /// Java `Collections.max(Collection)`.
    pub fn max(list: &PainlessList, arena: &ScriptArena) -> Result<DefValue, ScriptError> {
        let mut iter = list.items.iter().copied();
        let mut best = iter.next().ok_or(ScriptError::IndexOutOfBounds)?;
        for item in iter {
            if compare_def_values(&item, &best, arena)? == Ordering::Greater {
                best = item;
            }
        }
        Ok(best)
    }

    /// Java `Collections.min(Collection)`.
    pub fn min(list: &PainlessList, arena: &ScriptArena) -> Result<DefValue, ScriptError> {
        let mut iter = list.items.iter().copied();
        let mut best = iter.next().ok_or(ScriptError::IndexOutOfBounds)?;
        for item in iter {
            if compare_def_values(&item, &best, arena)? == Ordering::Less {
                best = item;
            }
        }
        Ok(best)
    }

    /// Java `Collections.frequency(Collection, Object)`.
    #[must_use]
    pub fn frequency(list: &PainlessList, value: &DefValue, arena: &ScriptArena) -> usize {
        list.items
            .iter()
            .filter(|item| item.structural_eq(value, arena))
            .count()
    }

    /// Java `Collections.binarySearch(List, key)`.
    pub fn binary_search(
        list: &PainlessList,
        key: &DefValue,
        arena: &ScriptArena,
    ) -> Result<i32, ScriptError> {
        Arrays::binary_search(&list.items, key, arena)
    }

    /// Java `Collections.copy(dest, src)`.
    pub fn copy(dest: &mut PainlessList, src: &PainlessList) -> Result<(), ScriptError> {
        if src.items.len() > dest.items.len() {
            return Err(ScriptError::IndexOutOfBounds);
        }
        let dest_slice = dest.as_mut_slice()?;
        dest_slice[..src.items.len()].copy_from_slice(&src.items);
        Ok(())
    }

    /// Java `Collections.fill(List, E)`.
    pub fn fill(list: &mut PainlessList, value: DefValue) -> Result<(), ScriptError> {
        list.as_mut_slice()?.fill(value);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Bounded Stream
// ---------------------------------------------------------------------------

/// A bounded, eagerly-evaluated Painless `Stream` pipeline.
///
/// Every stage and terminal operation charges the shared `max_steps` budget
/// and enforces `max_elements` on materialized outputs. Exhausting either cap
/// returns [`ScriptError::StreamLimitExceeded`] instead of running away.
#[derive(Debug, Clone)]
pub struct Stream {
    items: Vec<DefValue>,
    steps: usize,
    max_steps: usize,
    max_elements: usize,
}

impl Stream {
    /// Creates a stream over `values` using the default budgets.
    #[must_use]
    pub fn from_values(values: impl IntoIterator<Item = DefValue>) -> Self {
        Self {
            items: values.into_iter().collect(),
            steps: 0,
            max_steps: DEFAULT_STREAM_STEP_BUDGET,
            max_elements: DEFAULT_STREAM_ELEMENT_BUDGET,
        }
    }

    /// Creates a stream with explicit step and element budgets.
    #[must_use]
    pub fn with_budget(
        values: impl IntoIterator<Item = DefValue>,
        max_steps: usize,
        max_elements: usize,
    ) -> Self {
        Self {
            items: values.into_iter().collect(),
            steps: 0,
            max_steps,
            max_elements,
        }
    }

    /// Returns the number of consumed evaluation steps.
    #[must_use]
    pub const fn steps_used(&self) -> usize {
        self.steps
    }

    /// Returns the configured maximum step budget.
    #[must_use]
    pub const fn max_steps(&self) -> usize {
        self.max_steps
    }

    /// Returns the configured maximum element budget.
    #[must_use]
    pub const fn max_elements(&self) -> usize {
        self.max_elements
    }

    fn charge_step(&mut self) -> Result<(), ScriptError> {
        if self.steps >= self.max_steps {
            return Err(ScriptError::StreamLimitExceeded {
                kind: "steps",
                limit: self.max_steps,
            });
        }
        self.steps += 1;
        Ok(())
    }

    fn check_elements(&self, count: usize) -> Result<(), ScriptError> {
        if count > self.max_elements {
            return Err(ScriptError::StreamLimitExceeded {
                kind: "elements",
                limit: self.max_elements,
            });
        }
        Ok(())
    }

    /// Java `Stream.filter(Predicate)`.
    pub fn filter(
        mut self,
        mut predicate: impl FnMut(DefValue) -> Result<bool, ScriptError>,
    ) -> Result<Self, ScriptError> {
        let input = std::mem::take(&mut self.items);
        let mut output = Vec::new();
        for item in input {
            self.charge_step()?;
            if predicate(item)? {
                output.push(item);
                self.check_elements(output.len())?;
            }
        }
        self.items = output;
        Ok(self)
    }

    /// Java `Stream.map(Function)`.
    pub fn map(
        mut self,
        mut mapper: impl FnMut(DefValue) -> Result<DefValue, ScriptError>,
    ) -> Result<Self, ScriptError> {
        let input = std::mem::take(&mut self.items);
        let mut output = Vec::with_capacity(input.len());
        for item in input {
            self.charge_step()?;
            output.push(mapper(item)?);
            self.check_elements(output.len())?;
        }
        self.items = output;
        Ok(self)
    }

    /// Java `Stream.flatMap(Function)`.
    pub fn flat_map(
        mut self,
        mut mapper: impl FnMut(DefValue) -> Result<Vec<DefValue>, ScriptError>,
    ) -> Result<Self, ScriptError> {
        let input = std::mem::take(&mut self.items);
        let mut output = Vec::new();
        for item in input {
            self.charge_step()?;
            for produced in mapper(item)? {
                output.push(produced);
                self.check_elements(output.len())?;
            }
        }
        self.items = output;
        Ok(self)
    }

    /// Java `Stream.peek(Consumer)`.
    pub fn peek(
        mut self,
        mut consumer: impl FnMut(DefValue) -> Result<(), ScriptError>,
    ) -> Result<Self, ScriptError> {
        let input = std::mem::take(&mut self.items);
        for item in &input {
            self.charge_step()?;
            consumer(*item)?;
        }
        self.items = input;
        Ok(self)
    }

    /// Java `Stream.sorted()` using default Painless value ordering.
    pub fn sorted(mut self, arena: &ScriptArena) -> Result<Self, ScriptError> {
        for _ in 0..self.items.len() {
            self.charge_step()?;
        }
        let mut items = std::mem::take(&mut self.items);
        merge_sort(&mut items, arena, &mut |a, b| {
            compare_def_values(a, b, arena)
        })?;
        self.items = items;
        Ok(self)
    }

    /// Java `Stream.sorted(Comparator)`.
    pub fn sorted_by(
        mut self,
        arena: &ScriptArena,
        mut comparator: impl FnMut(&DefValue, &DefValue) -> Result<Ordering, ScriptError>,
    ) -> Result<Self, ScriptError> {
        for _ in 0..self.items.len() {
            self.charge_step()?;
        }
        let mut items = std::mem::take(&mut self.items);
        merge_sort(&mut items, arena, &mut comparator)?;
        self.items = items;
        Ok(self)
    }

    /// Java `Stream.distinct()`.
    pub fn distinct(mut self, arena: &ScriptArena) -> Result<Self, ScriptError> {
        let input = std::mem::take(&mut self.items);
        let mut output: Vec<DefValue> = Vec::new();
        for item in input {
            self.charge_step()?;
            if !output.iter().any(|seen| seen.structural_eq(&item, arena)) {
                output.push(item);
                self.check_elements(output.len())?;
            }
        }
        self.items = output;
        Ok(self)
    }

    /// Java `Stream.limit(long)`.
    pub fn limit(mut self, max: usize) -> Result<Self, ScriptError> {
        if self.items.len() > max {
            self.items.truncate(max);
        }
        Ok(self)
    }

    /// Java `Stream.skip(long)`.
    pub fn skip(mut self, count: usize) -> Self {
        if count >= self.items.len() {
            self.items.clear();
        } else {
            self.items.drain(..count);
        }
        self
    }

    /// Java `Stream.count()`.
    pub fn count(mut self) -> Result<i64, ScriptError> {
        let len = self.items.len();
        for _ in 0..len {
            self.charge_step()?;
        }
        self.check_elements(len)?;
        i64::try_from(len).map_err(|_| ScriptError::IllegalState)
    }

    /// Sums numeric elements as `f64`.
    pub fn sum(mut self) -> Result<f64, ScriptError> {
        let input = std::mem::take(&mut self.items);
        let mut sum = 0.0_f64;
        for item in &input {
            self.charge_step()?;
            sum += def_value_to_f64(item)?;
        }
        Ok(sum)
    }

    /// Averages numeric elements, returning `NaN` for an empty stream.
    pub fn average(mut self) -> Result<f64, ScriptError> {
        let input = std::mem::take(&mut self.items);
        if input.is_empty() {
            return Ok(f64::NAN);
        }
        let mut sum = 0.0_f64;
        for item in &input {
            self.charge_step()?;
            sum += def_value_to_f64(item)?;
        }
        Ok(sum / input.len() as f64)
    }

    /// Returns the minimum element, or `None` when empty.
    pub fn min(mut self, arena: &ScriptArena) -> Result<Option<DefValue>, ScriptError> {
        let input = std::mem::take(&mut self.items);
        let mut best: Option<DefValue> = None;
        for item in input {
            self.charge_step()?;
            if let Some(current) = best {
                if compare_def_values(&item, &current, arena)? == Ordering::Less {
                    best = Some(item);
                }
            } else {
                best = Some(item);
            }
        }
        Ok(best)
    }

    /// Returns the maximum element, or `None` when empty.
    pub fn max(mut self, arena: &ScriptArena) -> Result<Option<DefValue>, ScriptError> {
        let input = std::mem::take(&mut self.items);
        let mut best: Option<DefValue> = None;
        for item in input {
            self.charge_step()?;
            if let Some(current) = best {
                if compare_def_values(&item, &current, arena)? == Ordering::Greater {
                    best = Some(item);
                }
            } else {
                best = Some(item);
            }
        }
        Ok(best)
    }

    /// Java `Stream.anyMatch(Predicate)`.
    pub fn any_match(
        mut self,
        mut predicate: impl FnMut(DefValue) -> Result<bool, ScriptError>,
    ) -> Result<bool, ScriptError> {
        let input = std::mem::take(&mut self.items);
        for item in input {
            self.charge_step()?;
            if predicate(item)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Java `Stream.allMatch(Predicate)`.
    pub fn all_match(
        mut self,
        mut predicate: impl FnMut(DefValue) -> Result<bool, ScriptError>,
    ) -> Result<bool, ScriptError> {
        let input = std::mem::take(&mut self.items);
        for item in input {
            self.charge_step()?;
            if !predicate(item)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Java `Stream.noneMatch(Predicate)`.
    pub fn none_match(
        mut self,
        mut predicate: impl FnMut(DefValue) -> Result<bool, ScriptError>,
    ) -> Result<bool, ScriptError> {
        let input = std::mem::take(&mut self.items);
        for item in input {
            self.charge_step()?;
            if predicate(item)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Java `Stream.findFirst()`.
    pub fn find_first(mut self) -> Result<Option<DefValue>, ScriptError> {
        let first = self.items.first().copied();
        if first.is_some() {
            self.charge_step()?;
        }
        Ok(first)
    }

    /// Java `Stream.findAny()` (deterministic first element for sequential streams).
    pub fn find_any(self) -> Result<Option<DefValue>, ScriptError> {
        self.find_first()
    }

    /// Java `Stream.collect(Collector)` materializing into a [`PainlessList`].
    pub fn collect(mut self) -> Result<PainlessList, ScriptError> {
        let len = self.items.len();
        for _ in 0..len {
            self.charge_step()?;
        }
        self.check_elements(len)?;
        Ok(PainlessList::from_items(self.items))
    }

    /// Returns `true` when no elements remain.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Returns a borrowed slice of the current pipeline output.
    #[must_use]
    pub fn as_slice(&self) -> &[DefValue] {
        &self.items
    }

    /// Consumes the stream and returns its current pipeline values.
    #[must_use]
    pub fn to_vec(self) -> Vec<DefValue> {
        self.items
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn num(value: i64) -> DefValue {
        DefValue::from_i64(value)
    }

    #[test]
    fn list_map_set_basic_operations() {
        let arena = ScriptArena::with_default_limits();
        let mut list = PainlessList::new();
        list.add(num(3)).expect("add");
        list.add(num(1)).expect("add");
        list.add(num(2)).expect("add");
        list.sort(&arena).expect("sort");
        assert_eq!(list.as_slice(), &[num(1), num(2), num(3)]);
        assert_eq!(list.get(1), Ok(num(2)));
        assert_eq!(list.get(3), Err(ScriptError::IndexOutOfBounds));
        assert!(list.contains(&num(2), &arena));
        assert_eq!(list.index_of(&num(2), &arena), Some(1));
        assert_eq!(
            list.sub_list(1, 3).expect("sub").as_slice(),
            &[num(2), num(3)]
        );

        let mut map = PainlessMap::new();
        assert_eq!(map.put(num(1), num(10), &arena), Ok(None));
        assert_eq!(map.put(num(1), num(11), &arena), Ok(Some(num(10))));
        assert_eq!(map.get(&num(1), &arena), Some(num(11)));
        assert_eq!(map.get_or_default(&num(2), num(99), &arena), num(99));
        assert_eq!(map.values().as_slice(), &[num(11)]);

        let mut set = PainlessSet::new();
        assert_eq!(set.add(num(1), &arena), Ok(true));
        assert_eq!(set.add(num(1), &arena), Ok(false));
        assert_eq!(set.size(), 1);
    }

    #[test]
    fn unmodifiable_views_reject_mutation() {
        let arena = ScriptArena::with_default_limits();
        let mut list = Collections::unmodifiable_list(PainlessList::new());
        assert!(matches!(
            list.add(num(1)),
            Err(ScriptError::IllegalStateMessage(_))
        ));
        let mut map = Collections::unmodifiable_map(PainlessMap::new());
        assert!(matches!(
            map.put(num(1), num(2), &arena),
            Err(ScriptError::IllegalStateMessage(_))
        ));
    }

    #[test]
    fn stream_operations_and_caps_work() {
        let arena = ScriptArena::with_default_limits();
        let items: Vec<DefValue> = vec![1, 2, 2, 3, 4].into_iter().map(num).collect();
        let result = Stream::from_values(items.clone())
            .filter(|v| Ok(v.as_i64().is_some_and(|n| n % 2 == 0)))
            .expect("filter")
            .map(|v| Ok(DefValue::from_i64(v.as_i64().unwrap_or(0) * 10)))
            .expect("map")
            .distinct(&arena)
            .expect("distinct")
            .collect()
            .expect("collect");
        assert_eq!(result.as_slice(), &[num(20), num(40)]);
        assert_eq!(
            Stream::from_values(items.clone())
                .limit(2)
                .expect("limit")
                .skip(1)
                .count()
                .expect("count"),
            1
        );
        let err = Stream::with_budget(items, 2, 100)
            .filter(|_| Ok(true))
            .expect_err("step budget must trip");
        assert!(matches!(
            err,
            ScriptError::StreamLimitExceeded { kind: "steps", .. }
        ));
    }
}
