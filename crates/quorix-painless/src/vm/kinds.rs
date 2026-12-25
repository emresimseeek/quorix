//! Collections beyond `ArrayList`, `HashMap` and `HashSet`.
//!
//! They are plain lists and maps of the arena whose kind is noted in [`ScriptArena::kinds`]; sorted
//! ones are kept in order when they change, so that everything that reads them sees the order.

use super::ext::{Found, Kind, call_site, illegal, java_error};
use super::*;

const LIST_KINDS: &[&str] = &[
    "LinkedList",
    "ArrayDeque",
    "PriorityQueue",
    "Stack",
    "Vector",
];

/// A bound of a part of a sorted collection; the flag tells whether it belongs to the part.
type Bound = Option<(DefValue, bool)>;

fn empty_queue() -> ScriptError {
    java_error("no_such_element_exception", "")
}

impl Executor<'_, '_> {
    /// `new` of a collection class, `None` for any other class.
    pub(super) fn new_collection(&mut self, class: &str, args: &[RegValue]) -> Found {
        let kind = match class {
            "TreeMap" => "TreeMap",
            "LinkedHashMap" => "LinkedHashMap",
            "Hashtable" => "Hashtable",
            "IdentityHashMap" => "IdentityHashMap",
            "TreeSet" => "TreeSet",
            "LinkedHashSet" => "LinkedHashSet",
            other => match LIST_KINDS.iter().find(|kind| **kind == other) {
                Some(kind) => kind,
                None => return Ok(None),
            },
        };
        let mut kind = Kind::new(kind);
        let mut source = None;
        for arg in args {
            let value = self.boxed(arg.clone())?;
            if let Some(from) = self.kind_of(value) {
                if from.sorted() {
                    kind.order = from.order;
                }
                source = Some(value);
            } else if matches!(value.tag(), ValueTag::List | ValueTag::Map) {
                source = Some(value);
            } else if matches!(value.tag(), ValueTag::Function | ValueTag::Object) {
                kind.order = value;
            }
        }
        if class.ends_with("Map") || class == "Hashtable" {
            let map = self.map_from([])?;
            let map = self.with_kind(map, kind)?;
            if let Some(source) = source {
                let handle = source.as_chunk_ref().ok_or(ScriptError::TypeError)?;
                for (key, value) in self
                    .arena
                    .map_entries(handle)
                    .ok_or(ScriptError::TypeError)?
                {
                    self.put_entry(&map, key, value)?;
                }
            }
            return Ok(Some(map));
        }
        let list = self.list_from_items([])?;
        let list = self.with_kind(list, kind)?;
        if let Some(source) = source {
            for item in self.boxed_items(&from_def(source))? {
                self.add_to(&list, from_def(item))?;
            }
        }
        Ok(Some(list))
    }

    /// Place of `value` in sorted `items`: the index of an equal one or the index to insert at.
    fn place(
        &mut self,
        items: &[DefValue],
        order: DefValue,
        value: DefValue,
    ) -> Result<Result<usize, usize>, ScriptError> {
        let (mut low, mut high) = (0, items.len());
        while low < high {
            self.spend_fuel()?;
            let middle = usize::midpoint(low, high);
            match self.compare_by(order, items[middle], value)? {
                Ordering::Less => low = middle + 1,
                Ordering::Greater => high = middle,
                Ordering::Equal => return Ok(Ok(middle)),
            }
        }
        Ok(Err(low))
    }

    pub(super) fn kind_method(
        &mut self,
        kind: Kind,
        site: &CallSite,
        list: DefValue,
        args: &[RegValue],
    ) -> Found {
        let method = site.method.as_str();
        let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        match kind.class {
            "TreeSet" => self.tree_set_method(kind, method, handle, args),
            "Set" | "LinkedHashSet" => {
                if matches!(method, "add" | "addAll" | "remove" | "contains") {
                    let own = call_site("Set", method, args.len());
                    return self.invoke_set_method(&own, list, args).map(Some);
                }
                Ok(None)
            }
            "Map.Entry" | "ArrayList" => Ok(None),
            "PriorityQueue" => self.priority_method(kind, method, handle, args),
            _ => self.deque_method(kind, method, list, handle, args),
        }
    }

    fn deque_method(
        &mut self,
        kind: Kind,
        method: &str,
        list: DefValue,
        handle: ChunkHandle,
        args: &[RegValue],
    ) -> Found {
        let stack = matches!(kind.class, "Stack" | "Vector");
        let value = match (method, args) {
            ("offer" | "offerLast" | "addLast" | "addElement", [value]) => {
                let value = self.boxed(value.clone())?;
                self.arena.list_push(handle, value)?;
                RegValue::Bool(true)
            }
            ("push", [value]) if stack => {
                let kept = self.boxed(value.clone())?;
                self.arena.list_push(handle, kept)?;
                value.clone()
            }
            ("push" | "addFirst" | "offerFirst", [value]) => {
                let value = self.boxed(value.clone())?;
                let mut items = self.list_items(handle)?;
                self.charge_items(items.len())?;
                items.insert(0, value);
                self.rewrite_list(handle, &items)?;
                RegValue::Bool(true)
            }
            ("peek", []) if stack => {
                let items = self.list_items(handle)?;
                from_def(
                    *items
                        .last()
                        .ok_or_else(|| java_error("empty_stack_exception", ""))?,
                )
            }
            ("pop", []) if stack => match self.arena.list_pop(handle)? {
                Some(value) => from_def(value),
                None => return Err(java_error("empty_stack_exception", "")),
            },
            ("empty", []) => RegValue::Bool(self.list_items(handle)?.is_empty()),
            ("search", [value]) => {
                let value = self.boxed(value.clone())?;
                let items = self.list_items(handle)?;
                self.charge_items(items.len())?;
                let found = items
                    .iter()
                    .rposition(|item| item.structural_eq(&value, self.arena));
                RegValue::I32(found.map_or(-1, |at| (items.len() - at) as i32))
            }
            ("peek" | "peekFirst", []) => self
                .arena
                .list_get(handle, 0)
                .map_or(RegValue::Null, from_def),
            ("element" | "getFirst" | "firstElement", []) => {
                from_def(self.arena.list_get(handle, 0).ok_or_else(empty_queue)?)
            }
            ("peekLast", []) => self
                .list_items(handle)?
                .last()
                .map_or(RegValue::Null, |value| from_def(*value)),
            ("getLast" | "lastElement", []) => {
                from_def(*self.list_items(handle)?.last().ok_or_else(empty_queue)?)
            }
            ("poll" | "pollFirst", []) => self.take_first(handle)?.unwrap_or(RegValue::Null),
            ("pop" | "remove" | "removeFirst", []) => {
                self.take_first(handle)?.ok_or_else(empty_queue)?
            }
            ("pollLast", []) => self
                .arena
                .list_pop(handle)?
                .map_or(RegValue::Null, from_def),
            ("removeLast", []) => from_def(self.arena.list_pop(handle)?.ok_or_else(empty_queue)?),
            ("removeFirstOccurrence", [value]) => self.take_equal(handle, value, false)?,
            ("removeLastOccurrence", [value]) => self.take_equal(handle, value, true)?,
            ("remove", [value]) if kind.class == "ArrayDeque" => {
                self.take_equal(handle, value, false)?
            }
            ("descendingIterator", []) => {
                let mut items = self.list_items(handle)?;
                items.reverse();
                self.iterator_over(items)?
            }
            ("elements", []) => {
                let items = self.list_items(handle)?;
                self.iterator_over(items)?
            }
            ("removeAllElements", []) => {
                self.rewrite_list(handle, &[])?;
                RegValue::Null
            }
            ("removeElement", [value]) => self.take_equal(handle, value, false)?,
            ("insertElementAt" | "setElementAt" | "removeElementAt", _) => {
                let place = if method == "removeElementAt" { 0 } else { 1 };
                let place = usize::try_from(self.to_i32(arg_at(args, place)?)?)
                    .map_err(|_| ScriptError::IndexOutOfBounds)?;
                let mut items = self.list_items(handle)?;
                if place > items.len() || (method != "insertElementAt" && place == items.len()) {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                self.charge_items(items.len())?;
                if method == "removeElementAt" {
                    items.remove(place);
                } else {
                    let value = self.boxed(args[0].clone())?;
                    if method == "setElementAt" {
                        items[place] = value;
                    } else {
                        items.insert(place, value);
                    }
                }
                self.rewrite_list(handle, &items)?;
                RegValue::Null
            }
            ("elementAt", [index]) => {
                let index = u32::try_from(self.to_i32(index)?)
                    .map_err(|_| ScriptError::IndexOutOfBounds)?;
                from_def(
                    self.arena
                        .list_get(handle, index)
                        .ok_or(ScriptError::IndexOutOfBounds)?,
                )
            }
            _ => {
                let _ = list;
                return Ok(None);
            }
        };
        Ok(Some(value))
    }

    fn charge_items(&mut self, count: usize) -> Result<(), ScriptError> {
        // One unit of fuel for each kilobyte that moves.
        for _ in 0..=count / 64 {
            self.spend_fuel()?;
        }
        Ok(())
    }

    fn take_first(&mut self, handle: ChunkHandle) -> Result<Option<RegValue>, ScriptError> {
        let mut items = self.list_items(handle)?;
        if items.is_empty() {
            return Ok(None);
        }
        self.charge_items(items.len())?;
        let first = items.remove(0);
        self.rewrite_list(handle, &items)?;
        Ok(Some(from_def(first)))
    }

    fn take_equal(
        &mut self,
        handle: ChunkHandle,
        value: &RegValue,
        last: bool,
    ) -> Result<RegValue, ScriptError> {
        let value = self.boxed(value.clone())?;
        let mut items = self.list_items(handle)?;
        self.charge_items(items.len())?;
        let equal = |item: &DefValue| item.structural_eq(&value, self.arena);
        let found = if last {
            items.iter().rposition(equal)
        } else {
            items.iter().position(equal)
        };
        if let Some(at) = found {
            items.remove(at);
            self.rewrite_list(handle, &items)?;
        }
        Ok(RegValue::Bool(found.is_some()))
    }

    /// `PriorityQueue`: the same binary heap as in Java, because scripts can see its order.
    fn priority_method(
        &mut self,
        kind: Kind,
        method: &str,
        handle: ChunkHandle,
        args: &[RegValue],
    ) -> Found {
        let mut items = self.list_items(handle)?;
        let value = match (method, args) {
            ("add" | "offer", [value]) => {
                if value.is_null() {
                    return Err(ScriptError::NullPointer);
                }
                let value = self.boxed(value.clone())?;
                items.push(value);
                let mut at = items.len() - 1;
                while at > 0 {
                    self.spend_fuel()?;
                    let parent = (at - 1) / 2;
                    if self.compare_by(kind.order, value, items[parent])? != Ordering::Less {
                        break;
                    }
                    items.swap(at, parent);
                    at = parent;
                }
                self.rewrite_list(handle, &items)?;
                RegValue::Bool(true)
            }
            ("peek", []) => items
                .first()
                .map_or(RegValue::Null, |value| from_def(*value)),
            ("element", []) => from_def(*items.first().ok_or_else(empty_queue)?),
            ("poll" | "remove", []) => {
                if items.is_empty() {
                    if method == "remove" {
                        return Err(empty_queue());
                    }
                    return Ok(Some(RegValue::Null));
                }
                let first = items.swap_remove(0);
                self.sift_down(kind.order, &mut items, 0)?;
                self.rewrite_list(handle, &items)?;
                from_def(first)
            }
            ("remove", [value]) => {
                let value = self.boxed(value.clone())?;
                let found = items
                    .iter()
                    .position(|item| item.structural_eq(&value, self.arena));
                if let Some(at) = found {
                    items.swap_remove(at);
                    for at in (0..=at.min(items.len())).rev() {
                        self.sift_down(kind.order, &mut items, at)?;
                    }
                    self.rewrite_list(handle, &items)?;
                }
                RegValue::Bool(found.is_some())
            }
            ("comparator", []) => from_def(kind.order),
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    fn sift_down(
        &mut self,
        order: DefValue,
        items: &mut [DefValue],
        mut at: usize,
    ) -> Result<(), ScriptError> {
        loop {
            self.spend_fuel()?;
            let mut child = 2 * at + 1;
            if child >= items.len() {
                return Ok(());
            }
            if child + 1 < items.len()
                && self.compare_by(order, items[child], items[child + 1])? == Ordering::Greater
            {
                child += 1;
            }
            if self.compare_by(order, items[at], items[child])? != Ordering::Greater {
                return Ok(());
            }
            items.swap(at, child);
            at = child;
        }
    }

    fn bound(&mut self, value: &RegValue, inclusive: bool) -> Result<Bound, ScriptError> {
        Ok(Some((self.boxed(value.clone())?, inclusive)))
    }

    /// Bounds of `headSet`, `tailSet`, `subSet` and the same methods of maps.
    fn bounds(&mut self, method: &str, args: &[RegValue]) -> Result<(Bound, Bound), ScriptError> {
        let flag = |this: &Self, at: usize, default: bool| match args.get(at) {
            Some(value) => this.to_bool(value),
            None => Ok(default),
        };
        Ok(match (&method[..3], args.len()) {
            ("hea", _) => {
                let inclusive = flag(self, 1, false)?;
                (None, self.bound(arg_at(args, 0)?, inclusive)?)
            }
            ("tai", _) => {
                let inclusive = flag(self, 1, true)?;
                (self.bound(arg_at(args, 0)?, inclusive)?, None)
            }
            (_, 4) => {
                let (low, high) = (flag(self, 1, true)?, flag(self, 3, false)?);
                (self.bound(&args[0], low)?, self.bound(&args[2], high)?)
            }
            _ => (
                self.bound(arg_at(args, 0)?, true)?,
                self.bound(arg_at(args, 1)?, false)?,
            ),
        })
    }

    /// Range of sorted `items` between two bounds.
    fn part(
        &mut self,
        items: &[DefValue],
        order: DefValue,
        (low, high): (Bound, Bound),
    ) -> Result<(usize, usize), ScriptError> {
        if let (Some((low, _)), Some((high, _))) = (low, high)
            && self.compare_by(order, low, high)? == Ordering::Greater
        {
            return Err(illegal("fromKey > toKey"));
        }
        let from = match low {
            None => 0,
            Some((value, inclusive)) => match self.place(items, order, value)? {
                Ok(at) => at + usize::from(!inclusive),
                Err(at) => at,
            },
        };
        let to = match high {
            None => items.len(),
            Some((value, inclusive)) => match self.place(items, order, value)? {
                Ok(at) => at + usize::from(inclusive),
                Err(at) => at,
            },
        };
        Ok((from, to.max(from)))
    }

    /// Index of the neighbour of `value` that `ceiling`, `floor`, `higher` or `lower` ask for.
    fn neighbour(
        &mut self,
        items: &[DefValue],
        order: DefValue,
        method: &str,
        value: &RegValue,
    ) -> Result<Option<usize>, ScriptError> {
        let value = self.boxed(value.clone())?;
        let place = self.place(items, order, value)?;
        let found = match (&method[..3], place) {
            ("cei" | "flo", Ok(at)) => Some(at),
            ("hig", Ok(at)) => Some(at + 1),
            ("cei" | "hig", Err(at)) => Some(at),
            (_, Ok(at) | Err(at)) => at.checked_sub(1),
        };
        Ok(found.filter(|at| *at < items.len()))
    }

    fn sorted_set(
        &mut self,
        items: Vec<DefValue>,
        order: DefValue,
    ) -> Result<RegValue, ScriptError> {
        let list = self.list_from_items(items)?;
        self.with_kind(
            list,
            Kind {
                class: "TreeSet",
                order,
                fixed: false,
            },
        )
    }

    fn reversed(&mut self, order: DefValue) -> Result<DefValue, ScriptError> {
        let inner = if order.is_null() {
            ComparatorState::Natural
        } else {
            self.as_comparator(&from_def(order))?
        };
        self.boxed(RegValue::Comparator(Box::new(ComparatorState::Reversed(
            Box::new(inner),
        ))))
    }

    fn tree_set_method(
        &mut self,
        kind: Kind,
        method: &str,
        handle: ChunkHandle,
        args: &[RegValue],
    ) -> Found {
        let order = kind.order;
        let mut items = self.list_items(handle)?;
        self.arena
            .charge_native(items.len().saturating_mul(size_of::<DefValue>()) / 16)?;
        let value = match (method, args) {
            ("add", [value]) => {
                if value.is_null() && order.is_null() {
                    return Err(ScriptError::NullPointer);
                }
                let value = self.boxed(value.clone())?;
                match self.place(&items, order, value)? {
                    Ok(_) => RegValue::Bool(false),
                    Err(at) if at == items.len() => {
                        self.arena.list_push(handle, value)?;
                        RegValue::Bool(true)
                    }
                    Err(at) => {
                        self.charge_items(items.len())?;
                        items.insert(at, value);
                        self.rewrite_list(handle, &items)?;
                        RegValue::Bool(true)
                    }
                }
            }
            ("addAll", [source]) => {
                let mut changed = false;
                for item in self.boxed_items(source)? {
                    if let Some(added) =
                        self.tree_set_method(kind, "add", handle, &[from_def(item)])?
                    {
                        changed |= self.to_bool(&added)?;
                    }
                }
                RegValue::Bool(changed)
            }
            ("contains", [value]) => {
                let value = self.boxed(value.clone())?;
                RegValue::Bool(self.place(&items, order, value)?.is_ok())
            }
            ("remove", [value]) => {
                let value = self.boxed(value.clone())?;
                match self.place(&items, order, value)? {
                    Ok(at) => {
                        self.charge_items(items.len())?;
                        items.remove(at);
                        self.rewrite_list(handle, &items)?;
                        RegValue::Bool(true)
                    }
                    Err(_) => RegValue::Bool(false),
                }
            }
            ("first", []) => from_def(*items.first().ok_or_else(empty_queue)?),
            ("last", []) => from_def(*items.last().ok_or_else(empty_queue)?),
            ("pollFirst", []) => self.take_first(handle)?.unwrap_or(RegValue::Null),
            ("pollLast", []) => self
                .arena
                .list_pop(handle)?
                .map_or(RegValue::Null, from_def),
            ("ceiling" | "floor" | "higher" | "lower", [value]) => {
                let at = self.neighbour(&items, order, method, value)?;
                at.map_or(RegValue::Null, |at| from_def(items[at]))
            }
            ("headSet" | "tailSet" | "subSet", _) => {
                let bounds = self.bounds(method, args)?;
                let (from, to) = self.part(&items, order, bounds)?;
                self.sorted_set(items[from..to].to_vec(), order)?
            }
            ("descendingSet", []) => {
                items.reverse();
                let order = self.reversed(order)?;
                self.sorted_set(items, order)?
            }
            ("descendingIterator", []) => {
                items.reverse();
                self.iterator_over(items)?
            }
            ("comparator", []) => from_def(order),
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    pub(super) fn tree_map_method(
        &mut self,
        kind: Kind,
        method: &str,
        map: DefValue,
        args: &[RegValue],
    ) -> Found {
        let handle = map.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        let order = kind.order;
        let entries = self
            .arena
            .map_entries(handle)
            .ok_or(ScriptError::IllegalState)?;
        let keys: Vec<DefValue> = entries.iter().map(|(key, _)| *key).collect();
        self.arena
            .charge_native(keys.len().saturating_mul(size_of::<DefValue>()) / 16)?;
        let value = match (method, args) {
            ("put", [key, value]) => {
                if key.is_null() && order.is_null() {
                    return Err(ScriptError::NullPointer);
                }
                let key = self.boxed(key.clone())?;
                let value = self.boxed(value.clone())?;
                match self.place(&keys, order, key)? {
                    Ok(at) => {
                        self.arena.map_insert(handle, keys[at], value)?;
                        from_def(entries[at].1)
                    }
                    Err(at) => {
                        self.arena.map_insert(handle, key, value)?;
                        // A map keeps the order of insertion: put the later ones behind again.
                        for (key, value) in &entries[at..] {
                            self.spend_fuel()?;
                            self.arena.map_remove(handle, key);
                            self.arena.map_insert(handle, *key, *value)?;
                        }
                        RegValue::Null
                    }
                }
            }
            ("putAll", [source]) => {
                for (key, value) in self
                    .arena
                    .map_entries(map_handle(source)?)
                    .ok_or(ScriptError::TypeError)?
                {
                    self.tree_map_method(kind, "put", map, &[from_def(key), from_def(value)])?;
                }
                RegValue::Null
            }
            (
                "putIfAbsent" | "computeIfAbsent" | "computeIfPresent" | "compute" | "merge"
                | "replace",
                _,
            ) => {
                // Run on a plain copy of the entry, then put it into its place.
                let key = self.boxed(arg_at(args, 0)?.clone())?;
                let found = self.place(&keys, order, key)?;
                let one = match found {
                    Ok(at) => self.map_from([(key, entries[at].1)])?,
                    Err(_) => self.map_from([])?,
                };
                let result =
                    self.invoke_method(&call_site("Map", method, args.len()), one.clone(), args)?;
                match self.arena.map_get(map_handle(&one)?, &key) {
                    Some(value) => {
                        self.tree_map_method(kind, "put", map, &[from_def(key), from_def(value)])?;
                    }
                    None => {
                        if let Ok(at) = found {
                            self.arena.map_remove(handle, &keys[at]);
                        }
                    }
                }
                result
            }
            ("get" | "getOrDefault" | "containsKey" | "remove", [key, ..])
                if !order.is_null() && !(method == "remove" && args.len() == 2) =>
            {
                let key = self.boxed(key.clone())?;
                let found = self.place(&keys, order, key)?.ok();
                match method {
                    "containsKey" => RegValue::Bool(found.is_some()),
                    "remove" => match found {
                        Some(at) => {
                            self.arena.map_remove(handle, &keys[at]);
                            from_def(entries[at].1)
                        }
                        None => RegValue::Null,
                    },
                    _ => match found {
                        Some(at) => from_def(entries[at].1),
                        None => args.get(1).cloned().unwrap_or(RegValue::Null),
                    },
                }
            }
            ("firstKey", []) => from_def(*keys.first().ok_or_else(empty_queue)?),
            ("lastKey", []) => from_def(*keys.last().ok_or_else(empty_queue)?),
            ("firstEntry", []) => self.entry_at(&entries, Some(0))?,
            ("lastEntry", []) => self.entry_at(&entries, entries.len().checked_sub(1))?,
            ("pollFirstEntry" | "pollLastEntry", []) => {
                let at = if method == "pollFirstEntry" {
                    Some(0)
                } else {
                    entries.len().checked_sub(1)
                };
                let entry = self.entry_at(&entries, at)?;
                if let Some(key) = at.and_then(|at| keys.get(at)) {
                    self.arena.map_remove(handle, key);
                }
                entry
            }
            ("ceilingKey" | "floorKey" | "higherKey" | "lowerKey", [key]) => {
                let at = self.neighbour(&keys, order, method, key)?;
                at.map_or(RegValue::Null, |at| from_def(keys[at]))
            }
            ("ceilingEntry" | "floorEntry" | "higherEntry" | "lowerEntry", [key]) => {
                let at = self.neighbour(&keys, order, method, key)?;
                self.entry_at(&entries, at)?
            }
            ("headMap" | "tailMap" | "subMap", _) => {
                let bounds = self.bounds(method, args)?;
                let (from, to) = self.part(&keys, order, bounds)?;
                let part = self.map_from(entries[from..to].iter().copied())?;
                self.with_kind(part, kind)?
            }
            ("descendingMap", []) => {
                let part = self.map_from(entries.into_iter().rev())?;
                let order = self.reversed(order)?;
                self.with_kind(
                    part,
                    Kind {
                        class: "TreeMap",
                        order,
                        fixed: false,
                    },
                )?
            }
            ("navigableKeySet" | "keySet", []) => self.sorted_set(keys, order)?,
            ("descendingKeySet", []) => {
                let order = self.reversed(order)?;
                self.sorted_set(keys.into_iter().rev().collect(), order)?
            }
            ("comparator", []) => from_def(order),
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    fn entry_at(
        &mut self,
        entries: &[(DefValue, DefValue)],
        at: Option<usize>,
    ) -> Result<RegValue, ScriptError> {
        match at.and_then(|at| entries.get(at)) {
            Some((key, value)) => Ok(from_def(self.pair(*key, *value)?)),
            None => Ok(RegValue::Null),
        }
    }

    pub(super) fn collections_static(
        &mut self,
        owner: &str,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        let value = match (owner, method, args) {
            ("Collections", "addAll", [target, items]) => {
                let mut changed = false;
                for item in self.boxed_items(items)? {
                    let added = self.invoke_method(
                        &call_site("Collection", "add", 1),
                        target.clone(),
                        &[from_def(item)],
                    )?;
                    changed |= self.to_bool(&added).unwrap_or(true);
                }
                RegValue::Bool(changed)
            }
            ("Collections", "asLifoQueue", [deque]) => {
                // The stack behaves like a queue whose head is the last value.
                let mut items = self.boxed_items(deque)?;
                items.reverse();
                let list = self.list_from_items(items)?;
                self.with_kind(list, Kind::new("Stack"))?
            }
            ("Collections", "binarySearch", [list, key, order]) => {
                let items = self.boxed_items(list)?;
                let key = self.boxed(key.clone())?;
                let order = self.boxed(order.clone())?;
                RegValue::I32(match self.place(&items, order, key)? {
                    Ok(at) => at as i32,
                    Err(at) => -(at as i32) - 1,
                })
            }
            ("Collections", "disjoint", [left, right]) => {
                let left = self.boxed_items(left)?;
                let right = self.boxed_items(right)?;
                let mut disjoint = true;
                for item in &left {
                    self.charge_items(right.len())?;
                    if right
                        .iter()
                        .any(|other| other.structural_eq(item, self.arena))
                    {
                        disjoint = false;
                        break;
                    }
                }
                RegValue::Bool(disjoint)
            }
            ("Collections", "emptyEnumeration" | "emptyIterator" | "emptyListIterator", []) => {
                self.iterator_over(Vec::new())?
            }
            ("Collections", "emptyNavigableMap" | "emptySortedMap", []) => {
                let map = self.map_from([])?;
                self.with_kind(map, Kind::new("TreeMap"))?
            }
            ("Collections", "emptyNavigableSet" | "emptySortedSet", []) => {
                self.sorted_set(Vec::new(), DefValue::null())?
            }
            ("Collections", "enumeration", [source]) => {
                let items = self.boxed_items(source)?;
                self.iterator_over(items)?
            }
            ("Collections", "list", [source]) => {
                let RegValue::Iter(id) = self.unboxed(source) else {
                    return Err(ScriptError::TypeError);
                };
                let state = self
                    .iterators
                    .get(id)
                    .cloned()
                    .ok_or(ScriptError::IllegalState)?;
                let mut items = Vec::new();
                for item in &state.items[state.position..] {
                    items.push(self.boxed(item.clone())?);
                }
                self.list_from_items(items)?
            }
            ("Collections", "indexOfSubList" | "lastIndexOfSubList", [list, part]) => {
                let list = self.boxed_items(list)?;
                let part = self.boxed_items(part)?;
                let mut found = -1;
                if part.len() <= list.len() {
                    for at in 0..=list.len() - part.len() {
                        self.charge_items(part.len())?;
                        let same = list[at..at + part.len()]
                            .iter()
                            .zip(&part)
                            .all(|(a, b)| a.structural_eq(b, self.arena));
                        if same {
                            found = at as i32;
                            if method == "indexOfSubList" {
                                break;
                            }
                        }
                    }
                }
                RegValue::I32(found)
            }
            ("Collections", "max" | "min", [source, order]) => {
                let items = self.boxed_items(source)?;
                let picked = self.extended_method(
                    &call_site("Stream", method, 1),
                    &RegValue::Stream(items),
                    std::slice::from_ref(order),
                )?;
                match picked {
                    Some(RegValue::Optional(Some(value))) => from_def(value),
                    _ => return Err(empty_queue()),
                }
            }
            ("Collections", "nCopies", [count, value]) => {
                let count = usize::try_from(self.to_i32(count)?)
                    .map_err(|_| illegal("List length = -1"))?;
                let value = self.boxed(value.clone())?;
                self.arena
                    .charge_native(count.saturating_mul(size_of::<DefValue>()))?;
                self.list_from_items(std::iter::repeat_n(value, count))?
            }
            ("Collections", "newSetFromMap", [_]) => {
                let list = self.list_from_items([])?;
                self.with_kind(list, Kind::new("LinkedHashSet"))?
            }
            ("Collections", "replaceAll", [list, old, new]) => {
                let handle = list_handle(list)?;
                let old = self.boxed(old.clone())?;
                let new = self.boxed(new.clone())?;
                let mut changed = false;
                for (at, item) in self.list_items(handle)?.into_iter().enumerate() {
                    self.spend_fuel()?;
                    if item.structural_eq(&old, self.arena) {
                        self.arena.list_set(handle, at as u32, new)?;
                        changed = true;
                    }
                }
                RegValue::Bool(changed)
            }
            ("Collections", "reverseOrder", []) => {
                return self.invoke_comparator_static("reverseOrder", &[]).map(Some);
            }
            ("Collections", "reverseOrder", [order]) => {
                let order = self.boxed(order.clone())?;
                let order = self.reversed(order)?;
                self.unboxed(&from_def(order))
            }
            ("Collections", "rotate", [list, distance]) => {
                let handle = list_handle(list)?;
                let mut items = self.list_items(handle)?;
                if !items.is_empty() {
                    self.charge_items(items.len())?;
                    let by = i64::from(self.to_i32(distance)?).rem_euclid(items.len() as i64);
                    items.rotate_right(by as usize);
                    self.rewrite_list(handle, &items)?;
                }
                RegValue::Null
            }
            ("Collections", "shuffle", [list, random]) => {
                let handle = list_handle(list)?;
                let mut items = self.list_items(handle)?;
                for at in (2..=items.len()).rev() {
                    self.spend_fuel()?;
                    let Some(super::ext::Native::Random(random)) = self.native_mut(random) else {
                        return Err(ScriptError::TypeError);
                    };
                    let other = random.next_below(at as i32)? as usize;
                    items.swap(at - 1, other);
                }
                self.rewrite_list(handle, &items)?;
                RegValue::Null
            }
            ("Collections", "singleton", [value]) => {
                let value = self.boxed(value.clone())?;
                let list = self.list_from_items([value])?;
                self.with_kind(list, Kind::new("Set"))?
            }
            (
                "Collections",
                "unmodifiableCollection"
                | "unmodifiableNavigableMap"
                | "unmodifiableNavigableSet"
                | "unmodifiableSortedMap"
                | "unmodifiableSortedSet",
                [source],
            ) => source.clone(),
            ("Map.Entry", "comparingByKey" | "comparingByValue", _) => {
                let part = usize::from(method == "comparingByValue");
                let order = match args.first() {
                    Some(order) => self.as_comparator(order)?,
                    None => ComparatorState::Natural,
                };
                RegValue::Comparator(Box::new(ComparatorState::EntryPart(part, Box::new(order))))
            }
            ("Comparator", "comparing", [key, order]) => {
                let key = self.boxed(key.clone())?;
                let order = self.as_comparator(order)?;
                RegValue::Comparator(Box::new(ComparatorState::Keyed(key, Box::new(order))))
            }
            ("Comparator", "nullsFirst" | "nullsLast", [order]) => {
                let order = if order.is_null() {
                    ComparatorState::Natural
                } else {
                    self.as_comparator(order)?
                };
                RegValue::Comparator(Box::new(ComparatorState::Nulls(
                    method == "nullsFirst",
                    Box::new(order),
                )))
            }
            ("Collectors", ..) => return self.extended_collector(method, args),
            ("Arrays", "deepHashCode", [value]) => RegValue::I32(self.hash_value(value)?),
            _ => return Ok(None),
        };
        Ok(Some(value))
    }
}
