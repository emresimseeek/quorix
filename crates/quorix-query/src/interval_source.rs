//! The interval sources of Lucene 10 and their iterators, without anything about segments.
//!
//! The score of an `intervals` query depends on how Lucene rewrites the sources, not only on the
//! positions that match: disjunctions are pulled up out of filters and phrases, equal clauses are
//! merged, and every match counts `1 / (length - minimum length + 1)`. So the sources, their
//! rewriting and the iterators follow Lucene step by step.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::rc::Rc;

use quorix_common::{QuorixError, QuorixResult};

/// `start` and `end` of an iterator that has no intervals left.
pub(crate) const NO_MORE: i32 = i32::MAX;

/// `IndexSearcher.getMaxClauseCount()`.
const MAX_CLAUSES: usize = 1_024;

pub(crate) type SourceRef = Rc<Source>;

/// How the intervals of a source are compared with those of a reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Relation {
    ContainedBy,
    Containing,
    Overlapping,
    NotContainedBy,
    NotContaining,
    NotOverlapping,
}

impl Relation {
    /// Whether a document without intervals of the reference cannot match.
    pub(crate) fn needs_reference(self) -> bool {
        matches!(
            self,
            Self::ContainedBy | Self::Containing | Self::Overlapping
        )
    }
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Source {
    /// Text without tokens: matches nothing.
    Nothing,
    /// The positions of one term, or of all terms a pattern stands for.
    Leaf(usize),
    /// Sorted and without duplicates, as Lucene keeps them in a set.
    Or(Vec<SourceRef>),
    Ordered(Vec<SourceRef>),
    Unordered(Vec<SourceRef>),
    /// Clauses that follow each other directly.
    Block(Vec<SourceRef>),
    /// The same clause several times in a row.
    Repeat(SourceRef, usize),
    MaxGaps(SourceRef, i32),
    /// Wider by the positions before and after.
    Extend(SourceRef, i32, i32),
    /// The position before (`true`) or after an interval.
    Offset(SourceRef, bool),
    Related(Relation, SourceRef, SourceRef),
    /// Kept when the script with this number says so.
    Script(SourceRef, usize),
}

fn too_many_clauses() -> QuorixError {
    QuorixError::query_creation_failed(QuorixError::IllegalArgument {
        reason: "Too many disjunctions to expand".to_owned(),
    })
}

/// The shortest interval the source can match, as Lucene estimates it.
pub(crate) fn min_extent(source: &Source) -> i32 {
    match source {
        Source::Nothing => 0,
        Source::Leaf(_) | Source::Offset(..) => 1,
        Source::Or(subs) => subs.iter().map(|s| min_extent(s)).min().unwrap_or(i32::MAX),
        Source::Ordered(subs) | Source::Unordered(subs) | Source::Block(subs) => subs
            .iter()
            .fold(0_i32, |sum, s| sum.wrapping_add(min_extent(s))),
        Source::Repeat(inner, _)
        | Source::MaxGaps(inner, _)
        | Source::Related(_, inner, _)
        | Source::Script(inner, _) => min_extent(inner),
        Source::Extend(inner, before, after) => {
            let extent = before.wrapping_add(min_extent(inner)).wrapping_add(*after);
            if extent < 0 { i32::MAX } else { extent }
        }
    }
}

pub(crate) fn or(sources: Vec<SourceRef>) -> SourceRef {
    let mut flat = Vec::with_capacity(sources.len());
    for source in sources {
        match &*source {
            Source::Or(subs) => flat.extend(subs.iter().cloned()),
            _ => flat.push(source),
        }
    }
    flat.sort_unstable();
    flat.dedup();
    if flat.len() == 1
        && let Some(only) = flat.pop()
    {
        return only;
    }
    Rc::new(Source::Or(flat))
}

/// `IntervalsSource.pullUpDisjunctions`: the alternatives a source consists of.
pub(crate) fn alternatives(source: &SourceRef) -> QuorixResult<Vec<SourceRef>> {
    match &**source {
        Source::Nothing => Ok(Vec::new()),
        Source::Or(subs) => Ok(subs.clone()),
        Source::Ordered(subs) => pull_up_all(subs, Source::Ordered),
        Source::Unordered(subs) => pull_up_all(subs, Source::Unordered),
        Source::Extend(inner, before, after) => {
            let inner = alternatives(inner)?;
            if inner.is_empty() {
                return Ok(vec![Rc::clone(source)]);
            }
            Ok(inner
                .into_iter()
                .map(|s| Rc::new(Source::Extend(s, *before, *after)))
                .collect())
        }
        Source::Related(relation, inner, reference) => match relation {
            Relation::ContainedBy => Ok(split(reference)?
                .into_iter()
                .map(|r| Rc::new(Source::Related(*relation, Rc::clone(inner), r)))
                .collect()),
            Relation::Containing => Ok(split(inner)?
                .into_iter()
                .map(|s| Rc::new(Source::Related(*relation, s, Rc::clone(reference))))
                .collect()),
            Relation::Overlapping => {
                pull_up_all(&[Rc::clone(inner), Rc::clone(reference)], |mut pair| {
                    let reference = pair.pop().unwrap_or_else(|| Rc::new(Source::Nothing));
                    let inner = pair.pop().unwrap_or_else(|| Rc::new(Source::Nothing));
                    Source::Related(Relation::Overlapping, inner, reference)
                })
            }
            Relation::NotContainedBy | Relation::NotContaining | Relation::NotOverlapping => {
                Ok(vec![Rc::clone(source)])
            }
        },
        Source::Leaf(_)
        | Source::Block(_)
        | Source::Repeat(..)
        | Source::MaxGaps(..)
        | Source::Offset(..)
        | Source::Script(..) => Ok(vec![Rc::clone(source)]),
    }
}

/// `Disjunctions.splitDisjunctions`: alternatives of one position stay together.
fn split(source: &SourceRef) -> QuorixResult<Vec<SourceRef>> {
    let (single, longer): (Vec<_>, Vec<_>) = alternatives(source)?
        .into_iter()
        .partition(|s| min_extent(s) == 1);
    let mut out = Vec::with_capacity(longer.len() + 1);
    if !single.is_empty() {
        out.push(or(single));
    }
    out.extend(longer);
    Ok(out)
}

/// `Disjunctions.pullUp` over several clauses: one source for every combination of alternatives.
fn pull_up_all(
    sources: &[SourceRef],
    combine: impl Fn(Vec<SourceRef>) -> Source,
) -> QuorixResult<Vec<SourceRef>> {
    let mut rows: Vec<Vec<SourceRef>> = vec![Vec::with_capacity(sources.len())];
    for source in sources {
        let choices = split(source)?;
        if let [only] = choices.as_slice() {
            for row in &mut rows {
                row.push(Rc::clone(only));
            }
            continue;
        }
        if rows.len().saturating_mul(choices.len()) > MAX_CLAUSES {
            return Err(too_many_clauses());
        }
        rows = choices
            .iter()
            .flat_map(|choice| {
                rows.iter().map(|row| {
                    let mut longer = row.clone();
                    longer.push(Rc::clone(choice));
                    longer
                })
            })
            .collect();
    }
    Ok(rows.into_iter().map(|row| Rc::new(combine(row))).collect())
}

fn repeat(source: SourceRef, count: usize) -> SourceRef {
    if count == 1 {
        source
    } else {
        Rc::new(Source::Repeat(source, count))
    }
}

fn single_or(
    mut sources: Vec<SourceRef>,
    build: impl FnOnce(Vec<SourceRef>) -> Source,
) -> SourceRef {
    if sources.len() == 1
        && let Some(only) = sources.pop()
    {
        return only;
    }
    Rc::new(build(sources))
}

/// Clauses in the given order; equal neighbours become one repeated clause.
pub(crate) fn ordered(sources: Vec<SourceRef>) -> SourceRef {
    let mut runs: Vec<(SourceRef, usize)> = Vec::with_capacity(sources.len());
    for source in sources {
        match runs.last_mut() {
            Some((last, count)) if *last == source => *count += 1,
            _ => runs.push((source, 1)),
        }
    }
    let merged = runs.into_iter().map(|(s, n)| repeat(s, n)).collect();
    single_or(merged, Source::Ordered)
}

/// Clauses in any order; equal ones become one repeated clause.
pub(crate) fn unordered(sources: Vec<SourceRef>) -> SourceRef {
    let mut counts: Vec<(SourceRef, usize)> = Vec::with_capacity(sources.len());
    for source in sources {
        match counts.iter_mut().find(|(s, _)| *s == source) {
            Some((_, count)) => *count += 1,
            None => counts.push((source, 1)),
        }
    }
    let merged = counts.into_iter().map(|(s, n)| repeat(s, n)).collect();
    single_or(merged, Source::Unordered)
}

/// Two clauses in any order that do not share a position.
pub(crate) fn unordered_no_overlap(a: SourceRef, b: SourceRef) -> SourceRef {
    or(vec![
        ordered(vec![Rc::clone(&a), Rc::clone(&b)]),
        ordered(vec![b, a]),
    ])
}

/// Clauses that follow each other without a gap.
pub(crate) fn phrase(mut sources: Vec<SourceRef>) -> QuorixResult<SourceRef> {
    if sources.len() == 1
        && let Some(only) = sources.pop()
    {
        return Ok(only);
    }
    Ok(or(pull_up_all(&sources, |subs| {
        let mut flat = Vec::with_capacity(subs.len());
        for sub in subs {
            match &*sub {
                Source::Block(inner) => flat.extend(inner.iter().cloned()),
                _ => flat.push(sub),
            }
        }
        Source::Block(flat)
    })?))
}

pub(crate) fn max_gaps(gaps: i32, source: &SourceRef) -> QuorixResult<SourceRef> {
    Ok(or(alternatives(source)?
        .into_iter()
        .map(|s| Rc::new(Source::MaxGaps(s, gaps)))
        .collect()))
}

pub(crate) fn extend(source: SourceRef, before: i32, after: i32) -> SourceRef {
    Rc::new(Source::Extend(source, before, after))
}

pub(crate) fn related(
    relation: Relation,
    source: SourceRef,
    reference: SourceRef,
) -> QuorixResult<SourceRef> {
    let with_reference = |r| Rc::new(Source::Related(relation, Rc::clone(&source), r));
    let with_source = |s| Rc::new(Source::Related(relation, s, Rc::clone(&reference)));
    Ok(match relation {
        Relation::ContainedBy | Relation::NotContainedBy => {
            or(split(&reference)?.into_iter().map(with_reference).collect())
        }
        Relation::Containing | Relation::NotContaining => {
            or(split(&source)?.into_iter().map(with_source).collect())
        }
        Relation::Overlapping | Relation::NotOverlapping => {
            Rc::new(Source::Related(relation, source, reference))
        }
    })
}

/// Intervals of `source` that end before an interval of `reference` starts.
pub(crate) fn before(source: SourceRef, reference: SourceRef) -> QuorixResult<SourceRef> {
    let reach = extend(Rc::new(Source::Offset(reference, true)), i32::MAX, 0);
    related(Relation::ContainedBy, source, reach)
}

/// Intervals of `source` that start after an interval of `reference` has ended.
pub(crate) fn after(source: SourceRef, reference: SourceRef) -> QuorixResult<SourceRef> {
    let reach = extend(Rc::new(Source::Offset(reference, false)), 0, i32::MAX);
    related(Relation::ContainedBy, source, reach)
}

/// Walks over the minimal intervals of one source in one document.
///
/// `start` and `end` are `-1` before the first call of `advance` and [`NO_MORE`] after the last.
pub(crate) trait Intervals {
    /// Goes to the next interval and returns its start.
    fn advance(&mut self) -> i32;
    fn start(&self) -> i32;
    fn end(&self) -> i32;
    fn gaps(&self) -> i32;
    fn width(&self) -> i32 {
        self.end().wrapping_sub(self.start()).wrapping_add(1)
    }
}

type Walker = Box<dyn Intervals>;

/// The positions and scripts of the document that is looked at.
pub(crate) trait DocSource {
    /// Sorted positions of a leaf, empty when the document does not have it.
    fn positions(&mut self, leaf: usize) -> QuorixResult<Rc<[i32]>>;
    /// Asks a script whether an interval stays.
    fn accepts(&self, script: usize) -> Box<dyn FnMut(i32, i32, i32) -> bool>;
}

/// The iterator of a source, or nothing when the document cannot match.
pub(crate) fn walk(source: &Source, doc: &mut dyn DocSource) -> QuorixResult<Option<Walker>> {
    let all = |subs: &[SourceRef], doc: &mut dyn DocSource| -> QuorixResult<Option<Vec<Walker>>> {
        let mut out = Vec::with_capacity(subs.len());
        for sub in subs {
            match walk(sub, doc)? {
                Some(walker) => out.push(walker),
                None => return Ok(None),
            }
        }
        Ok(Some(out))
    };
    Ok(match source {
        Source::Nothing => None,
        Source::Leaf(leaf) => {
            let positions = doc.positions(*leaf)?;
            (!positions.is_empty()).then(|| {
                Box::new(TermWalker {
                    positions,
                    next: 0,
                    current: -1,
                }) as Walker
            })
        }
        Source::Or(subs) => {
            let mut walkers = Vec::with_capacity(subs.len());
            for sub in subs {
                walkers.extend(walk(sub, doc)?);
            }
            (!walkers.is_empty()).then(|| Box::new(OrWalker::new(walkers)) as Walker)
        }
        Source::Ordered(subs) => {
            all(subs, doc)?.map(|subs| Box::new(OrderedWalker::new(subs)) as Walker)
        }
        Source::Unordered(subs) => {
            all(subs, doc)?.map(|subs| Box::new(UnorderedWalker::new(subs)) as Walker)
        }
        Source::Block(subs) => all(subs, doc)?.map(|subs| {
            Box::new(BlockWalker {
                subs,
                start: -1,
                end: -1,
            }) as Walker
        }),
        Source::Repeat(inner, count) => {
            walk(inner, doc)?.map(|inner| Box::new(RepeatWalker::new(inner, *count)) as Walker)
        }
        Source::MaxGaps(inner, gaps) => {
            let gaps = *gaps;
            walk(inner, doc)?.map(|inner| {
                Box::new(FilterWalker {
                    inner,
                    accept: Box::new(move |_, _, g| g <= gaps),
                }) as Walker
            })
        }
        Source::Script(inner, script) => {
            let accept = doc.accepts(*script);
            walk(inner, doc)?.map(|inner| Box::new(FilterWalker { inner, accept }) as Walker)
        }
        Source::Extend(inner, before, after) => walk(inner, doc)?.map(|inner| {
            Box::new(ExtendWalker {
                inner,
                before: *before,
                after: *after,
            }) as Walker
        }),
        Source::Offset(inner, before) => walk(inner, doc)?.map(|inner| {
            Box::new(OffsetWalker {
                inner,
                before: *before,
            }) as Walker
        }),
        Source::Related(relation, inner, reference) => {
            let Some(inner) = walk(inner, doc)? else {
                return Ok(None);
            };
            match walk(reference, doc)? {
                Some(mut reference) => {
                    let has_reference = reference.advance() != NO_MORE;
                    Some(Box::new(RelatedWalker {
                        inner,
                        reference,
                        has_reference,
                        done: false,
                        relation: *relation,
                    }))
                }
                None if relation.needs_reference() => None,
                None => Some(inner),
            }
        }
    })
}

struct TermWalker {
    positions: Rc<[i32]>,
    next: usize,
    current: i32,
}

impl Intervals for TermWalker {
    fn advance(&mut self) -> i32 {
        self.current = self.positions.get(self.next).copied().unwrap_or(NO_MORE);
        self.next += 1;
        self.current
    }
    fn start(&self) -> i32 {
        self.current
    }
    fn end(&self) -> i32 {
        self.current
    }
    fn gaps(&self) -> i32 {
        0
    }
}

/// Walkers ordered by one end of their interval rising and the other one falling.
type Queue = BinaryHeap<Reverse<(i32, Reverse<i32>, usize)>>;

struct OrWalker {
    subs: Vec<Walker>,
    /// By end, the shortest first.
    queue: Queue,
    current: Option<usize>,
    /// `-1` before the first interval, [`NO_MORE`] after the last.
    outside: i32,
}

impl OrWalker {
    fn new(mut subs: Vec<Walker>) -> Self {
        let mut queue = Queue::with_capacity(subs.len());
        for (at, sub) in subs.iter_mut().enumerate() {
            sub.advance();
            queue.push(Reverse((sub.end(), Reverse(sub.start()), at)));
        }
        Self {
            subs,
            queue,
            current: None,
            outside: -1,
        }
    }

    fn top(&self) -> Option<usize> {
        self.queue.peek().map(|Reverse((_, _, at))| *at)
    }
}

impl Intervals for OrWalker {
    fn advance(&mut self) -> i32 {
        if let Some(current) = self.current {
            let (start, end) = (self.subs[current].start(), self.subs[current].end());
            while let Some(&Reverse((sub_end, Reverse(sub_start), at))) = self.queue.peek() {
                let contains =
                    start >= sub_start && start <= sub_end && end >= sub_start && end <= sub_end;
                if !contains {
                    break;
                }
                self.queue.pop();
                if self.subs[at].advance() != NO_MORE {
                    let sub = &self.subs[at];
                    self.queue
                        .push(Reverse((sub.end(), Reverse(sub.start()), at)));
                }
            }
            if self.queue.is_empty() {
                self.outside = NO_MORE;
            }
        }
        self.current = self.top();
        self.start()
    }
    fn start(&self) -> i32 {
        self.current.map_or(self.outside, |c| self.subs[c].start())
    }
    fn end(&self) -> i32 {
        self.current.map_or(self.outside, |c| self.subs[c].end())
    }
    fn gaps(&self) -> i32 {
        self.current.map_or(0, |c| self.subs[c].gaps())
    }
}

struct OrderedWalker {
    subs: Vec<Walker>,
    start: i32,
    end: i32,
    gaps: i32,
    /// The clause to go on with.
    at: usize,
}

impl OrderedWalker {
    fn new(mut subs: Vec<Walker>) -> Self {
        subs[0].advance();
        Self {
            subs,
            start: -1,
            end: -1,
            gaps: -1,
            at: 1,
        }
    }
}

impl Intervals for OrderedWalker {
    fn advance(&mut self) -> i32 {
        self.start = NO_MORE;
        self.end = NO_MORE;
        self.gaps = NO_MORE;
        let mut last_start = i32::MAX;
        let mut minimizing = false;
        loop {
            let mut prev_end = self.subs[self.at - 1].end();
            loop {
                if prev_end >= last_start {
                    return self.start;
                }
                let Some(current) = self.subs.get_mut(self.at) else {
                    break;
                };
                if minimizing && current.start() > prev_end {
                    break;
                }
                loop {
                    if current.end() >= last_start {
                        return self.start;
                    }
                    let start = current.advance();
                    if start == NO_MORE {
                        return self.start;
                    }
                    if start > prev_end {
                        break;
                    }
                }
                self.at += 1;
                prev_end = current.end();
            }
            self.start = self.subs[0].start();
            if self.start == NO_MORE {
                self.end = NO_MORE;
                return NO_MORE;
            }
            let last = &self.subs[self.subs.len() - 1];
            self.end = last.end();
            last_start = last.start();
            self.gaps = self
                .subs
                .iter()
                .fold(self.width(), |gaps, sub| gaps.wrapping_sub(sub.width()));
            self.at = 1;
            if self.subs[0].advance() == NO_MORE {
                return self.start;
            }
            minimizing = true;
        }
    }
    fn start(&self) -> i32 {
        self.start
    }
    fn end(&self) -> i32 {
        self.end
    }
    fn gaps(&self) -> i32 {
        self.gaps
    }
}

struct UnorderedWalker {
    subs: Vec<Walker>,
    /// By start, the longest first.
    queue: Queue,
    start: i32,
    end: i32,
    gaps: i32,
    queue_end: i32,
}

impl UnorderedWalker {
    fn new(subs: Vec<Walker>) -> Self {
        let mut this = Self {
            queue: Queue::with_capacity(subs.len()),
            subs,
            start: -1,
            end: -1,
            gaps: 0,
            queue_end: -1,
        };
        for at in 0..this.subs.len() {
            if !this.pull(at) {
                break;
            }
        }
        this
    }

    /// Moves one clause on and puts it back into the queue while it has intervals.
    fn pull(&mut self, at: usize) -> bool {
        let sub = &mut self.subs[at];
        if sub.advance() == NO_MORE {
            return false;
        }
        self.queue_end = self.queue_end.max(sub.end());
        self.queue
            .push(Reverse((sub.start(), Reverse(sub.end()), at)));
        true
    }

    fn pop_and_pull(&mut self) {
        if let Some(Reverse((_, _, at))) = self.queue.pop() {
            self.pull(at);
        }
    }

    /// Start and end of the first clause, as long as every clause has an interval.
    fn top(&self) -> Option<(i32, i32)> {
        if self.queue.len() < self.subs.len() {
            return None;
        }
        self.queue
            .peek()
            .map(|Reverse((start, Reverse(end), _))| (*start, *end))
    }
}

impl Intervals for UnorderedWalker {
    fn advance(&mut self) -> i32 {
        while self.top().is_some_and(|(start, _)| start == self.start) {
            self.pop_and_pull();
        }
        if self.top().is_none() {
            self.start = NO_MORE;
            self.end = NO_MORE;
            return NO_MORE;
        }
        while let Some((start, end)) = self.top() {
            self.start = start;
            self.end = self.queue_end;
            self.gaps = self
                .subs
                .iter()
                .fold(self.width(), |gaps, sub| gaps.wrapping_sub(sub.width()));
            if end == self.end {
                break;
            }
            self.pop_and_pull();
            if self.end != self.queue_end {
                break;
            }
        }
        self.start
    }
    fn start(&self) -> i32 {
        self.start
    }
    fn end(&self) -> i32 {
        self.end
    }
    fn gaps(&self) -> i32 {
        self.gaps
    }
}

struct BlockWalker {
    subs: Vec<Walker>,
    start: i32,
    end: i32,
}

impl BlockWalker {
    fn find(&mut self) -> Option<()> {
        let more = |walker: &mut Walker| (walker.advance() != NO_MORE).then_some(());
        more(&mut self.subs[0])?;
        let mut at = 1;
        while at < self.subs.len() {
            let prev_end = self.subs[at - 1].end();
            while self.subs[at].start() <= prev_end {
                more(&mut self.subs[at])?;
            }
            if self.subs[at].start() == prev_end.wrapping_add(1) {
                at += 1;
            } else {
                more(&mut self.subs[0])?;
                at = 1;
            }
        }
        Some(())
    }
}

impl Intervals for BlockWalker {
    fn advance(&mut self) -> i32 {
        let found = self.find().is_some();
        self.start = if found { self.subs[0].start() } else { NO_MORE };
        self.end = if found {
            self.subs[self.subs.len() - 1].end()
        } else {
            NO_MORE
        };
        self.start
    }
    fn start(&self) -> i32 {
        self.start
    }
    fn end(&self) -> i32 {
        self.end
    }
    fn gaps(&self) -> i32 {
        0
    }
}

/// `count` intervals of one source in a row.
struct RepeatWalker {
    inner: Walker,
    /// The last `count` intervals, the oldest at `first`.
    window: Vec<(i32, i32)>,
    first: usize,
    started: bool,
    exhausted: bool,
}

impl RepeatWalker {
    fn new(inner: Walker, count: usize) -> Self {
        Self {
            inner,
            window: vec![(-1, -1); count],
            first: 0,
            started: false,
            exhausted: false,
        }
    }

    fn fill(&mut self, slot: usize) -> bool {
        if self.inner.advance() == NO_MORE {
            self.exhausted = true;
            return false;
        }
        self.window[slot] = (self.inner.start(), self.inner.end());
        true
    }
}

impl Intervals for RepeatWalker {
    fn advance(&mut self) -> i32 {
        if self.exhausted {
            return NO_MORE;
        }
        if self.started {
            let oldest = self.first;
            self.first = (self.first + 1) % self.window.len();
            self.fill(oldest);
        } else {
            for slot in 0..self.window.len() {
                if !self.fill(slot) {
                    return NO_MORE;
                }
            }
            self.started = true;
        }
        self.start()
    }
    fn start(&self) -> i32 {
        if self.exhausted {
            NO_MORE
        } else {
            self.window[self.first].0
        }
    }
    fn end(&self) -> i32 {
        if self.exhausted {
            NO_MORE
        } else {
            let count = self.window.len();
            self.window[(self.first + count - 1) % count].1
        }
    }
    fn gaps(&self) -> i32 {
        self.end()
            .wrapping_sub(self.start())
            .wrapping_add(1)
            .wrapping_sub(self.width())
    }
    /// Lucene subtracts the end from the start here; for clauses of one position it is the same.
    fn width(&self) -> i32 {
        self.window.iter().fold(0_i32, |sum, (start, end)| {
            sum.wrapping_add(start.wrapping_sub(*end).wrapping_add(1))
        })
    }
}

struct FilterWalker {
    inner: Walker,
    accept: Box<dyn FnMut(i32, i32, i32) -> bool>,
}

impl Intervals for FilterWalker {
    fn advance(&mut self) -> i32 {
        loop {
            let start = self.inner.advance();
            if start == NO_MORE || (self.accept)(start, self.inner.end(), self.inner.gaps()) {
                return start;
            }
        }
    }
    fn start(&self) -> i32 {
        self.inner.start()
    }
    fn end(&self) -> i32 {
        self.inner.end()
    }
    fn gaps(&self) -> i32 {
        self.inner.gaps()
    }
}

struct ExtendWalker {
    inner: Walker,
    before: i32,
    after: i32,
}

impl Intervals for ExtendWalker {
    fn advance(&mut self) -> i32 {
        self.inner.advance();
        self.start()
    }
    fn start(&self) -> i32 {
        match self.inner.start() {
            -1 => -1,
            NO_MORE => NO_MORE,
            start => start.saturating_sub(self.before).max(0),
        }
    }
    fn end(&self) -> i32 {
        match self.inner.end() {
            -1 => -1,
            NO_MORE => NO_MORE,
            end => end.saturating_add(self.after).min(NO_MORE - 1),
        }
    }
    fn gaps(&self) -> i32 {
        self.inner.gaps()
    }
}

struct OffsetWalker {
    inner: Walker,
    before: bool,
}

impl Intervals for OffsetWalker {
    fn advance(&mut self) -> i32 {
        self.inner.advance();
        self.start()
    }
    fn start(&self) -> i32 {
        if self.before {
            match self.inner.start() {
                -1 => -1,
                NO_MORE => NO_MORE,
                start => (start - 1).max(0),
            }
        } else {
            match self.inner.end() {
                -1 => -1,
                NO_MORE => NO_MORE,
                end => (end + 1).min(NO_MORE - 1),
            }
        }
    }
    fn end(&self) -> i32 {
        self.start()
    }
    fn gaps(&self) -> i32 {
        0
    }
}

struct RelatedWalker {
    inner: Walker,
    reference: Walker,
    has_reference: bool,
    /// A positive relation ran out of references: nothing can match any more.
    done: bool,
    relation: Relation,
}

impl RelatedWalker {
    /// Moves the reference on while `behind` says it cannot decide yet.
    fn seek(&mut self, behind: impl Fn(&dyn Intervals, &dyn Intervals) -> bool) -> bool {
        while behind(&*self.reference, &*self.inner) {
            if self.reference.advance() == NO_MORE {
                self.has_reference = false;
                return false;
            }
        }
        true
    }

    fn matches(&mut self) -> bool {
        match self.relation {
            Relation::ContainedBy => {
                self.seek(|b, a| b.end() < a.end()) && self.reference.start() <= self.inner.start()
            }
            Relation::Containing => {
                self.seek(|b, a| b.start() < a.start() && b.end() < a.end())
                    && self.inner.start() <= self.reference.start()
                    && self.inner.end() >= self.reference.end()
            }
            Relation::Overlapping => {
                self.seek(|b, a| b.end() < a.start()) && self.reference.start() <= self.inner.end()
            }
            Relation::NotContainedBy => {
                !self.seek(|b, a| b.end() < a.end()) || self.inner.start() < self.reference.start()
            }
            Relation::NotContaining => {
                !self.seek(|b, a| b.start() < a.start() && b.end() < a.end())
                    || self.reference.start() > self.inner.end()
            }
            Relation::NotOverlapping => {
                !self.seek(|b, a| b.end() < a.start()) || self.reference.start() > self.inner.end()
            }
        }
    }
}

impl Intervals for RelatedWalker {
    fn advance(&mut self) -> i32 {
        loop {
            if self.done || (!self.has_reference && self.relation.needs_reference()) {
                self.done = true;
                return NO_MORE;
            }
            let start = self.inner.advance();
            if start == NO_MORE || !self.has_reference || self.matches() {
                return start;
            }
        }
    }
    fn start(&self) -> i32 {
        if self.done {
            NO_MORE
        } else {
            self.inner.start()
        }
    }
    fn end(&self) -> i32 {
        if self.done { NO_MORE } else { self.inner.end() }
    }
    fn gaps(&self) -> i32 {
        self.inner.gaps()
    }
}

/// `IntervalScorer.freq`: every interval counts less the longer it is than the shortest possible
/// one. Nothing when the document has no interval.
pub(crate) fn frequency(walker: &mut dyn Intervals, min_extent: i32) -> Option<f32> {
    if walker.advance() == NO_MORE {
        return None;
    }
    let mut freq = 0.0_f32;
    loop {
        // Not `width()`: repeated clauses count with everything that lies between them.
        let length = walker.end().wrapping_sub(walker.start()).wrapping_add(1);
        let extra = length.wrapping_sub(min_extent).wrapping_add(1);
        // Lucene adds a double to a float: every step is rounded.
        freq = (f64::from(freq) + 1.0 / f64::from(extra.max(1))) as f32;
        if walker.advance() == NO_MORE {
            return Some(freq);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each leaf is one word of the text, `a` = 0, `b` = 1 and so on.
    struct Text(&'static str);

    impl DocSource for Text {
        fn positions(&mut self, leaf: usize) -> QuorixResult<Rc<[i32]>> {
            Ok((0_i32..)
                .zip(self.0.bytes())
                .filter(|(_, b)| usize::from(*b - b'a') == leaf)
                .map(|(at, _)| at)
                .collect())
        }
        fn accepts(&self, _script: usize) -> Box<dyn FnMut(i32, i32, i32) -> bool> {
            Box::new(|start, _, _| start % 2 == 0)
        }
    }

    fn leaf(name: char) -> SourceRef {
        Rc::new(Source::Leaf(name as usize - 'a' as usize))
    }

    fn found(source: &SourceRef, text: &'static str) -> Vec<(i32, i32, i32)> {
        let mut out = Vec::new();
        if let Some(mut walker) = walk(source, &mut Text(text)).expect("walk") {
            while walker.advance() != NO_MORE {
                out.push((walker.start(), walker.end(), walker.gaps()));
            }
        }
        out
    }

    fn freq(source: &SourceRef, text: &'static str) -> Option<f32> {
        let mut walker = walk(source, &mut Text(text)).expect("walk")?;
        frequency(&mut *walker, min_extent(source))
    }

    #[test]
    fn combinations_keep_only_the_shortest_intervals() {
        let ab = || vec![leaf('a'), leaf('b')];
        // Text, source, intervals as (start, end, gaps).
        let cases = [
            (ordered(ab()), "acaxb", vec![(2, 4, 1)]),
            (unordered(ab()), "aab", vec![(1, 2, 0)]),
            (unordered(ab()), "baxa", vec![(0, 1, 0)]),
            (phrase(ab()).expect("phrase"), "axbab", vec![(3, 4, 0)]),
            (or(vec![ordered(ab()), leaf('c')]), "acb", vec![(1, 1, 0)]),
            (
                ordered(vec![leaf('a'), leaf('a')]),
                "axaa",
                vec![(0, 2, 1), (2, 3, 0)],
            ),
            (
                unordered_no_overlap(leaf('a'), leaf('b')),
                "axba",
                vec![(0, 2, 1), (2, 3, 0)],
            ),
            (
                max_gaps(0, &unordered(ab())).expect("gaps"),
                "axba",
                vec![(2, 3, 0)],
            ),
            (
                Rc::new(Source::Script(leaf('a'), 0)),
                "aaa",
                vec![(0, 0, 0), (2, 2, 0)],
            ),
        ];
        for (source, text, expected) in cases {
            assert_eq!(found(&source, text), expected, "{source:?} on {text}");
        }
    }

    #[test]
    fn relations_compare_with_the_reference() {
        // `a` at 0, 2 and 6; the reference `b..c` at 1 to 3 and 7 to 8.
        let text = "abacdxabc";
        let reference = || ordered(vec![leaf('b'), leaf('c')]);
        let starts = |source: QuorixResult<SourceRef>| -> Vec<i32> {
            found(&source.expect("source"), text)
                .iter()
                .map(|(start, _, _)| *start)
                .collect()
        };
        let run = |relation| starts(related(relation, leaf('a'), reference()));
        assert_eq!(run(Relation::ContainedBy), [2]);
        assert_eq!(run(Relation::Overlapping), [2]);
        assert_eq!(run(Relation::NotContainedBy), [0, 6]);
        assert_eq!(run(Relation::NotOverlapping), [0, 6]);
        assert_eq!(starts(before(leaf('a'), reference())), [0, 2, 6]);
        assert_eq!(starts(after(leaf('a'), reference())), [6]);
        assert_eq!(
            starts(related(Relation::Containing, reference(), leaf('a'))),
            [1]
        );
        assert_eq!(
            starts(related(Relation::NotContaining, reference(), leaf('a'))),
            [7]
        );
        // Without a reference nothing or everything stays.
        assert!(starts(related(Relation::Overlapping, leaf('a'), leaf('z'))).is_empty());
        assert_eq!(
            starts(related(Relation::NotOverlapping, leaf('a'), leaf('z'))),
            [0, 2, 6]
        );
    }

    #[test]
    fn longer_intervals_count_less_than_the_shortest_possible_one() {
        let long = || phrase(vec![leaf('a'), leaf('b')]).expect("phrase");
        assert_eq!(freq(&long(), "ab"), Some(1.0));
        assert_eq!(freq(&ordered(vec![leaf('a'), leaf('b')]), "axb"), Some(0.5));
        // The shortest alternative has one position, so the phrase counts half.
        assert_eq!(freq(&or(vec![long(), leaf('c')]), "ab"), Some(0.5));
        // A repeated clause is as long as everything between its first and its last interval.
        let twice = ordered(vec![leaf('a'), leaf('a')]);
        assert_eq!(freq(&twice, "aa"), Some(0.5));
        assert_eq!(freq(&twice, "axxa"), Some(0.25));
        assert_eq!(freq(&leaf('d'), "ab"), None);
    }

    #[test]
    fn alternatives_are_pulled_out_of_phrases_and_gaps() {
        let long = ordered(vec![leaf('a'), leaf('b')]);
        let choice = or(vec![Rc::clone(&long), leaf('c'), leaf('d')]);
        let limited = max_gaps(3, &ordered(vec![choice, leaf('e')])).expect("gaps");
        // `c` and `d` stay together, the longer alternative gets its own clause.
        assert_eq!(alternatives(&limited).expect("alternatives").len(), 2);

        let wide: Vec<SourceRef> = (0..11)
            .map(|i| {
                let pair = |j| Rc::new(Source::Leaf(j));
                or(vec![
                    ordered(vec![pair(4 * i), pair(4 * i + 1)]),
                    ordered(vec![pair(4 * i + 2), pair(4 * i + 3)]),
                ])
            })
            .collect();
        assert!(phrase(wide).is_err(), "2048 combinations are too many");
    }
}
