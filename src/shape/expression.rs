use generational_box::{AnyStorage, GenerationalBox, Owner, SyncStorage};
use lru::LruCache;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::{
    fmt::Debug,
    hash::Hash,
    num::NonZeroUsize,
    ops::{
        Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, Div, DivAssign, Mul, MulAssign,
        Neg, Rem, RemAssign, Sub, SubAssign,
    },
    sync::{Mutex, OnceLock, RwLock},
};

use crate::egglog_utils::{self, SerializedEGraph, extract_expr};
use egglog::var;

type ExprBox = GenerationalBox<Vec<Term>, SyncStorage>;

pub static EXPR_OWNER: OnceLock<Owner<SyncStorage>> = OnceLock::new();
static SIMPLIFY_CACHE: OnceLock<Mutex<LruCache<IntegerExpression, IntegerExpression>>> =
    OnceLock::new();
static INTERVAL_SIMPLIFY_CACHE: OnceLock<Mutex<LruCache<IntervalSimplifyKey, IntegerExpression>>> =
    OnceLock::new();
static EXPRESSION_INTERNER: OnceLock<RwLock<FxHashMap<Vec<Term>, ExprBox>>> = OnceLock::new();

const MAX_CACHED_SIMPLIFICATIONS: usize = 10_000;

pub fn expr(e: impl Into<IntegerExpression>) -> IntegerExpression {
    e.into()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DimInterval {
    pub min: i64,
    pub max: i64,
}

impl DimInterval {
    pub fn new(min: i64, max: i64) -> Self {
        assert!(min <= max, "DimInterval min ({min}) must be <= max ({max})");
        Self { min, max }
    }

    pub fn unbounded() -> Self {
        Self {
            min: 0,
            max: i64::MAX,
        }
    }
}

pub type DynDimIntervals = FxHashMap<crate::shape::Symbol, DimInterval>;

#[derive(Clone, PartialEq, Eq, Hash)]
struct IntervalSimplifyKey {
    expr: IntegerExpression,
    intervals: Vec<(crate::shape::Symbol, DimInterval)>,
}

fn canonical_intervals(intervals: &DynDimIntervals) -> Vec<(crate::shape::Symbol, DimInterval)> {
    let mut intervals = intervals.iter().map(|(&c, &i)| (c, i)).collect::<Vec<_>>();
    intervals.sort_by_key(|(c, _)| *c);
    intervals
}

#[derive(Copy, Clone)]
pub struct IntegerExpression {
    pub terms: ExprBox,
}

/// The convenience alias (ruling 2026-08-13): `IntegerExpression` is
/// the official name — the Rust mirror of the egglog `IntExpr`
/// datatype — and `IntExpr` is the short form for call sites.
pub type IntExpr = IntegerExpression;

impl Serialize for IntegerExpression {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        // Access the Vec<Term> inside the GenerationalBox and serialize it
        self.terms.read().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for IntegerExpression {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let terms = Vec::<Term>::deserialize(deserializer)?;
        Ok(IntegerExpression::new(terms))
    }
}

impl IntegerExpression {
    pub fn new(terms: Vec<Term>) -> Self {
        let interner = EXPRESSION_INTERNER.get_or_init(|| RwLock::new(FxHashMap::default()));

        // Fast path: check if expression already exists (read lock only)
        {
            let read_guard = interner.read().unwrap();
            if let Some(&existing) = read_guard.get(&terms) {
                return Self { terms: existing };
            }
        }

        // Slow path: need to insert (write lock)
        let mut write_guard = interner.write().unwrap();

        // Double-check after acquiring write lock (another thread may have inserted)
        if let Some(&existing) = write_guard.get(&terms) {
            return Self { terms: existing };
        }

        let box_ = EXPR_OWNER
            .get_or_init(SyncStorage::owner)
            .insert(terms.clone());
        write_guard.insert(terms, box_);
        Self { terms: box_ }
    }

    /// Clear all interned expressions. Call this between major operations
    /// (like search iterations) when no expressions are expected to be in use.
    /// WARNING: Any existing IntegerExpression handles will become invalid after this call.
    pub fn clear_interner() {
        if let Some(interner) = EXPRESSION_INTERNER.get() {
            let mut write_guard = interner.write().unwrap();
            for (_, box_) in write_guard.drain() {
                box_.recycle();
            }
        }
        // Also clear the simplify cache since it contains IntegerExpression keys
        if let Some(cache) = SIMPLIFY_CACHE.get() {
            cache.lock().unwrap().clear();
        }
        if let Some(cache) = INTERVAL_SIMPLIFY_CACHE.get() {
            cache.lock().unwrap().clear();
        }
    }

    /// Returns the number of interned expressions (for debugging/monitoring)
    pub fn interner_size() -> usize {
        EXPRESSION_INTERNER
            .get()
            .map(|i| i.read().unwrap().len())
            .unwrap_or(0)
    }
}

impl Hash for IntegerExpression {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.terms.read().hash(state);
    }
}

impl Default for IntegerExpression {
    fn default() -> Self {
        IntegerExpression::new(vec![])
    }
}

/// A single term of a symbolic expression such as a variable, number or operation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Term {
    Num(i64),
    Var(crate::shape::Symbol),
    /// A structural per-axis COORDINATE atom (P1 ruling 2026-08-07):
    /// `Coord(k)` is "coordinate of axis k of the iota being recorded" —
    /// positional, de-Bruijn-style, so an IntegerExpression holding coords means
    /// exactly what it says wherever it is used as an iota value function.
    /// Only `Graph::iota`'s closure mints these (via `IntegerExpression::coord`);
    /// they are structurally disjoint from named symbols (`Var`), so no
    /// character is ever reserved and no collision is possible. Coords
    /// lower to `CoordVar` in the recorded model; named symbols lower to
    /// `IntVar`. A coord leaking anywhere outside an iota value fails
    /// loudly (dim positions reject compound terms; the recorder bails on
    /// out-of-range axes).
    Coord(u8),
    Add,
    Sub,
    Mul,
    Div,
    CeilDiv,
    Mod,
    Min,
    Max,
    And,
    Or,
    Gte,
    Lt,
}

impl std::fmt::Debug for Term {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Term::Num(n) => write!(f, "{n}"),
            Term::Var(c) => write!(f, "{c}"),
            Term::Coord(k) => write!(f, "c{k}"),
            Term::Add => write!(f, "+"),
            Term::Sub => write!(f, "-"),
            Term::Mul => write!(f, "*"),
            Term::Div => write!(f, "/"),
            Term::Mod => write!(f, "%"),
            Term::Min => write!(f, "min"),
            Term::CeilDiv => write!(f, "^/"),
            Term::Max => write!(f, "max"),
            Term::And => write!(f, "&&"),
            Term::Or => write!(f, "||"),
            Term::Gte => write!(f, ">="),
            Term::Lt => write!(f, "<"),
        }
    }
}

impl Default for Term {
    fn default() -> Self {
        Self::Num(0)
    }
}

impl Term {
    pub fn as_op(self) -> Option<fn(i64, i64) -> Option<i64>> {
        match self {
            Term::Add => Some(|a, b| a.checked_add(b)),
            Term::Sub => Some(|a, b| a.checked_sub(b)),
            Term::Mul => Some(|a, b| a.checked_mul(b)),
            Term::Div => Some(|a, b| a.checked_div(b)),
            Term::Mod => Some(|a, b| a.checked_rem(b)),
            Term::Max => Some(|a, b| Some(a.max(b))),
            Term::Min => Some(|a, b| Some(a.min(b))),
            Term::And => Some(|a, b| Some((a != 0 && b != 0) as i64)),
            Term::Or => Some(|a, b| Some((a != 0 || b != 0) as i64)),
            Term::Gte => Some(|a, b| Some((a >= b) as i64)),
            Term::Lt => Some(|a, b| Some((a < b) as i64)),
            Term::CeilDiv => Some(|a, b| {
                let q = a.checked_div(b)?;
                if a.checked_rem(b)? != 0 {
                    q.checked_add(1)
                } else {
                    Some(q)
                }
            }),
            _ => None,
        }
    }
    pub fn to_egglog(self) -> String {
        match self {
            Term::Add => "MAdd",
            Term::Sub => "MSub",
            Term::Mul => "MMul",
            Term::Div => "MDiv",
            Term::Mod => "MMod",
            Term::Max => "MMax",
            Term::Min => "MMin",
            Term::CeilDiv => "MCeilDiv",
            Term::Gte => "MGte",
            Term::Lt => "MLt",
            _ => panic!("egglog doesn't implement {self:?}"),
        }
        .to_string()
    }
}

impl<T> PartialEq<T> for IntegerExpression
where
    for<'a> &'a T: Into<IntegerExpression>,
{
    fn eq(&self, other: &T) -> bool {
        // Equals-approximation. For proper equality checking, use .egglog_equals (more expensive)
        *self.terms.read() == *other.into().terms.read()
    }
}

impl From<&IntegerExpression> for IntegerExpression {
    fn from(value: &IntegerExpression) -> Self {
        *value
    }
}

impl Eq for IntegerExpression {}

impl Debug for IntegerExpression {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut symbols = vec![];
        for term in self.terms.read().iter() {
            let new_symbol = match term {
                Term::Num(n) => n.to_string(),
                Term::Var(c) => c.to_string(),
                Term::Coord(k) => format!("c{k}"),
                Term::Max => format!(
                    "max({}, {})",
                    symbols.pop().unwrap(),
                    symbols.pop().unwrap()
                ),
                Term::Min => format!(
                    "min({}, {})",
                    symbols.pop().unwrap(),
                    symbols.pop().unwrap()
                ),
                _ => format!(
                    "({}{term:?}{})",
                    symbols.pop().unwrap(),
                    symbols.pop().unwrap()
                ),
            };
            symbols.push(new_symbol);
        }
        write!(f, "{}", symbols.pop().unwrap_or_default())
    }
}

impl std::fmt::Display for IntegerExpression {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl IntegerExpression {
    /// Mint the coordinate atom for axis `k` — only `Graph::iota`'s
    /// closure hands these out (P1 ruling 2026-08-07). Positional: the
    /// atom means "axis k of whichever iota value function it appears
    /// in" — an expression holding coords behaves exactly as written
    /// wherever it is used.
    pub(crate) fn coord(axis: usize) -> Self {
        assert!(axis < 256, "iota rank is capped at 256 axes");
        IntegerExpression::new(vec![Term::Coord(axis as u8)])
    }

    /// Does this expression contain any coordinate atoms?
    pub fn contains_coords(&self) -> bool {
        self.terms
            .read()
            .iter()
            .any(|term| matches!(term, Term::Coord(_)))
    }

    pub fn to_egglog(&self) -> String {
        let mut symbols = vec![];
        for term in self.terms.read().iter() {
            let new_symbol = match term {
                Term::Num(n) => format!("(MNum {n})"),
                Term::Var(c) => format!("(MVar {})", c.egglog_literal()),
                Term::Coord(k) => format!("(MVar \"#{k}\")"),
                Term::Max => format!(
                    "(MMax {} {})",
                    symbols.pop().unwrap(),
                    symbols.pop().unwrap()
                ),
                Term::Min => format!(
                    "(MMin {} {})",
                    symbols.pop().unwrap(),
                    symbols.pop().unwrap()
                ),
                _ => format!(
                    "({} {} {})",
                    term.to_egglog(),
                    symbols.pop().unwrap(),
                    symbols.pop().unwrap()
                ),
            };
            symbols.push(new_symbol);
        }
        symbols.pop().unwrap_or_default()
    }

    /// Simplify the expression to its minimal terms
    #[tracing::instrument(skip_all)]
    pub fn simplify(self) -> Self {
        if self.terms.read().len() == 1 {
            return self;
        }

        // Early exit for ((M*X)+N) pattern where M and N are integers, X is var
        {
            let terms = self.terms.read();
            if terms.len() == 5
                && let (Term::Num(_), Term::Var(_), Term::Num(_), Term::Mul, Term::Add) =
                    (terms[0], terms[1], terms[2], terms[3], terms[4])
            {
                return self;
            }
        }

        egglog_simplify(self)
    }

    /// Simplify the expression under dynamic-dimension interval assumptions.
    ///
    /// Rewrites using these bounds are only valid for assignments inside the
    /// provided intervals, so this uses a cache distinct from unconstrained
    /// simplification.
    #[tracing::instrument(skip_all)]
    pub fn simplify_with_intervals(self, intervals: &DynDimIntervals) -> Self {
        if intervals.is_empty() {
            return self.simplify();
        }
        egglog_simplify_with_intervals(self, intervals)
    }
    pub fn as_num(&self) -> Option<i64> {
        if let Term::Num(n) = self.terms.read()[0]
            && self.terms.read().len() == 1
        {
            return Some(n);
        }
        None
    }
    pub fn len(&self) -> usize {
        self.terms.read().len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Minimum
    pub fn min(self, rhs: impl Into<Self>) -> Self {
        let rhs = rhs.into();
        if rhs == self || rhs == i64::MAX {
            return self;
        }
        if let (Some(a), Some(b)) = (self.as_num(), rhs.as_num()) {
            return a.min(b).into();
        }
        let mut terms = rhs.terms.read().clone();
        terms.extend(self.terms.read().iter().copied());
        terms.push(Term::Min);
        IntegerExpression::new(terms)
    }
    /// Maximum
    pub fn max<E: Into<IntegerExpression>>(self, rhs: E) -> Self {
        let rhs = rhs.into();
        if rhs == self || self == i64::MAX {
            return self;
        }
        if rhs == i64::MAX {
            return rhs;
        }
        if let (Some(a), Some(b)) = (self.as_num(), rhs.as_num()) {
            return a.max(b).into();
        }
        let mut terms = rhs.terms.read().clone();
        terms.extend(self.terms.read().iter().copied());
        terms.push(Term::Max);
        IntegerExpression::new(terms)
    }
    /// Greater than or equals
    pub fn gte<E: Into<IntegerExpression>>(self, rhs: E) -> Self {
        let rhs = rhs.into();
        if rhs == self {
            return true.into();
        }
        if rhs == i64::MAX {
            return false.into();
        }
        if let (Some(a), Some(b)) = (self.as_num(), rhs.as_num()) {
            return (a >= b).into();
        }
        let mut terms = rhs.terms.read().clone();
        terms.extend(self.terms.read().iter().copied());
        terms.push(Term::Gte);
        IntegerExpression::new(terms)
    }
    /// Ceil Division
    pub fn ceil_div<E: Into<IntegerExpression>>(self, rhs: E) -> Self {
        let rhs = rhs.into();
        let mut terms = rhs.terms.read().clone();
        terms.extend(self.terms.read().iter().copied());
        terms.push(Term::CeilDiv);
        IntegerExpression::new(terms)
    }
    /// Floor Division
    pub fn floor_div<E: Into<IntegerExpression>>(self, rhs: E) -> Self {
        let rhs = rhs.into();
        if rhs == 1 {
            return self;
        }
        if self == 0 {
            return 0.into();
        }
        if self == rhs {
            return 1.into();
        }
        if let (Some(a), Some(b)) = (self.as_num(), rhs.as_num())
            && let Some(c) = floor_div_i64(a, b)
        {
            return c.into();
        }

        // Shape dimensions are non-negative, so the existing integer Div term
        // evaluates with floor semantics for dynamic shape expressions.
        let mut terms = rhs.terms.read().clone();
        terms.extend(self.terms.read().iter().copied());
        terms.push(Term::Div);
        IntegerExpression::new(terms)
    }
    /// Less than
    pub fn lt<E: Into<IntegerExpression>>(self, rhs: E) -> Self {
        let rhs = rhs.into();
        if rhs == self {
            return false.into();
        }
        if let Some(n) = rhs.as_num() {
            let self_terms = self.terms.read();
            if self_terms.len() >= 3
                && self_terms.last() == Some(&Term::Mod)
                && self_terms.first() == Some(&Term::Num(n))
                && is_valid_rpn_expression(&self_terms[1..self_terms.len() - 1])
            {
                return true.into();
            }
        }
        if let (Some(a), Some(b)) = (self.as_num(), rhs.as_num()) {
            return (a < b).into();
        }
        let mut terms = rhs.terms.read().clone();
        terms.extend(self.terms.read().iter().copied());
        terms.push(Term::Lt);
        IntegerExpression::new(terms)
    }
    /// Substitute an expression for a variable
    pub fn substitute(
        self,
        var: impl Into<crate::shape::Symbol>,
        expr: impl Into<IntegerExpression>,
    ) -> Self {
        let var = var.into();
        let mut new_terms = vec![];
        let t = expr.into().terms.read();
        for term in self.terms.read().iter() {
            match term {
                Term::Var(c) if *c == var => {
                    for t in t.iter() {
                        new_terms.push(*t);
                    }
                }
                _ => {
                    new_terms.push(*term);
                }
            }
        }
        IntegerExpression::new(new_terms)
    }
    /// Evaluate the expression with no variables. Returns Some(value) if no variables are required, otherwise returns None.
    pub fn to_usize(&self) -> Option<usize> {
        self.exec(&FxHashMap::default())
    }
    /// Evaluate the expression with one value for all variables.
    pub fn exec_single_var(&self, value: usize) -> usize {
        let mut stack = Vec::new();
        self.exec_single_var_stack(value, &mut stack)
    }
    /// Evaluate the expression with one value for all variables, returning None on failure.
    pub fn exec_single_var_checked(&self, value: usize) -> Option<usize> {
        let mut stack = Vec::new();
        for term in self.terms.read().iter() {
            match term {
                Term::Num(n) => stack.push(*n),
                Term::Var(_) => stack.push(value as i64),
                _ => {
                    let a = stack.pop()?;
                    let b = stack.pop()?;
                    stack.push(term.as_op()?(a, b)?);
                }
            }
        }
        Some(stack.pop()? as usize)
    }
    /// Evaluate the expression with one value for all variables. Uses a provided stack
    pub fn exec_single_var_stack(&self, value: usize, stack: &mut Vec<i64>) -> usize {
        for term in self.terms.read().iter() {
            match term {
                Term::Num(n) => stack.push(*n),
                Term::Var(_) => stack.push(value as i64),
                _ => {
                    let a = stack.pop().unwrap();
                    let b = stack.pop().unwrap();
                    stack.push(term.as_op().unwrap()(a, b).unwrap());
                }
            }
        }
        stack.pop().unwrap() as usize
    }
    /// Evaluate the expression given variables.
    pub fn exec(&self, variables: &crate::shape::DynMap) -> Option<usize> {
        self.exec_stack(variables, &mut Vec::new())
    }
    /// Evaluate the expression given variables. This function requires a stack to be given for use as storage
    pub fn exec_stack(
        &self,
        variables: &crate::shape::DynMap,
        stack: &mut Vec<i64>,
    ) -> Option<usize> {
        for term in self.terms.read().iter() {
            match term {
                Term::Num(n) => stack.push(*n),
                Term::Var(c) => stack.push(*variables.get(c)? as i64),
                _ => {
                    let a = stack.pop().unwrap();
                    let b = stack.pop().unwrap();
                    stack.push(term.as_op().unwrap()(a, b).unwrap());
                }
            }
        }
        stack.pop().map(|i| i as usize)
    }
    /// Retrieve all symbols in the expression.
    pub fn to_symbols(&self) -> Vec<crate::shape::Symbol> {
        self.terms
            .read()
            .iter()
            .filter_map(|t| match t {
                Term::Var(c) => Some(*c),
                _ => None,
            })
            .collect()
    }
    /// Resolve all known variables from dyn map into real values
    pub fn resolve_vars(&self, dyn_map: &crate::shape::DynMap) -> IntegerExpression {
        let new_terms: Vec<Term> = self
            .terms
            .read()
            .iter()
            .map(|term| {
                if let Term::Var(v) = *term
                    && let Some(val) = dyn_map.get(&v)
                {
                    Term::Num(*val as i64)
                } else {
                    *term
                }
            })
            .collect();
        IntegerExpression::new(new_terms)
    }
    /// Equality under the expression algebra. Structurally equal spellings
    /// are equal without egglog; only differing spellings pay for a
    /// saturation (a fresh e-graph per call).
    pub fn egglog_equal(self, rhs: impl Into<IntegerExpression>) -> bool {
        let rhs = rhs.into();
        self == rhs || self.egglog_equal_saturating(rhs)
    }

    /// Equality under the expression algebra and `facts`: each
    /// dimension's interval, and the conditions that hold on every call
    /// ([`crate::shape::DimFacts`]). With no facts this is
    /// [`Self::egglog_equal`].
    pub fn egglog_equal_under(
        self,
        rhs: impl Into<IntegerExpression>,
        facts: &crate::shape::DimFacts,
    ) -> bool {
        let rhs = rhs.into();
        if self.egglog_equal(rhs) {
            return true;
        }
        if facts.is_empty() {
            return false;
        }
        let vars = self.to_symbols().into_iter().chain(rhs.to_symbols());
        let mut program = String::new();
        program.push_str(&egglog_utils::base::base_expression_egglog_with_intervals());
        program.push('\n');
        program.push_str(&egglog_utils::base::base_cleanup_egglog());
        program.push('\n');
        program.push_str(crate::shape::facts::fact_rules_egglog());
        program.push_str(&facts.egglog(vars));
        program.push_str(&format!("(let expr_lhs {})\n", self.to_egglog()));
        program.push_str(&format!("(let expr_rhs {})\n", rhs.to_egglog()));
        program.push_str(
            "(run-schedule
                (repeat 6 (seq (saturate expr) interval_expr (saturate facts)))
                (saturate base_cleanup)
                (saturate cleanup)
            )\n",
        );
        program.push_str("(check (= expr_lhs expr_rhs))\n");
        let mut egraph = egglog::EGraph::default();
        let commands = egraph
            .parser
            .get_program_from_string(None, &program)
            .expect("failed to parse egglog program");
        match egraph.run_program(commands) {
            Ok(_) => true,
            Err(egglog::Error::CheckError(_, _)) => false,
            Err(err) => panic!("failed to run egglog program: {err}"),
        }
    }

    /// Run proper equality check inside egglog
    #[tracing::instrument(skip_all)]
    fn egglog_equal_saturating(self, rhs: IntegerExpression) -> bool {
        let lhs_expr = self.to_egglog();
        let rhs_expr = rhs.to_egglog();
        let mut program = String::new();
        program.push_str(&egglog_utils::base::base_expression_egglog());
        program.push('\n');
        program.push_str(&egglog_utils::base::base_cleanup_egglog());
        program.push('\n');
        program.push_str(&format!("(let expr_lhs {lhs_expr})\n"));
        program.push_str(&format!("(let expr_rhs {rhs_expr})\n"));
        program.push_str(
            "(run-schedule
                (saturate expr)
                (saturate base_cleanup)
                (saturate cleanup)
            )",
        );
        program.push('\n');
        program.push_str("(check (= expr_lhs expr_rhs))\n");

        let mut egraph = egglog::EGraph::default();
        let commands = egraph
            .parser
            .get_program_from_string(None, &program)
            .expect("failed to parse egglog program");
        let span = tracing::span!(tracing::Level::INFO, "to_egglog");
        let _entered = span.enter();
        match egraph.run_program(commands) {
            Ok(_) => true,
            Err(err) => {
                if matches!(err, egglog::Error::CheckError(_, _)) {
                    return false;
                }
                panic!("failed to run egglog program: {err}");
            }
        }
    }
}

fn is_valid_rpn_expression(terms: &[Term]) -> bool {
    let mut depth = 0usize;
    for term in terms {
        match term {
            Term::Num(_) | Term::Var(_) => depth += 1,
            _ => {
                if depth < 2 {
                    return false;
                }
                depth -= 1;
            }
        }
    }
    depth == 1
}

fn floor_div_i64(a: i64, b: i64) -> Option<i64> {
    let q = a.checked_div(b)?;
    let r = a.checked_rem(b)?;
    if r != 0 && ((r > 0) != (b > 0)) {
        q.checked_sub(1)
    } else {
        Some(q)
    }
}

impl From<Term> for IntegerExpression {
    fn from(value: Term) -> Self {
        IntegerExpression::new(vec![value])
    }
}

impl From<crate::shape::Symbol> for IntegerExpression {
    fn from(value: crate::shape::Symbol) -> Self {
        IntegerExpression::new(vec![Term::Var(value)])
    }
}

impl From<&str> for IntegerExpression {
    fn from(value: &str) -> Self {
        IntegerExpression::new(vec![Term::Var(crate::shape::Symbol::new(value))])
    }
}

impl From<char> for IntegerExpression {
    fn from(value: char) -> Self {
        IntegerExpression::new(vec![Term::Var(crate::shape::Symbol::from(value))])
    }
}

impl From<&char> for IntegerExpression {
    fn from(value: &char) -> Self {
        IntegerExpression::new(vec![Term::Var(crate::shape::Symbol::from(*value))])
    }
}

impl From<usize> for IntegerExpression {
    fn from(value: usize) -> Self {
        IntegerExpression::new(vec![Term::Num(value as i64)])
    }
}

impl From<&usize> for IntegerExpression {
    fn from(value: &usize) -> Self {
        IntegerExpression::new(vec![Term::Num(*value as i64)])
    }
}

impl From<i32> for IntegerExpression {
    fn from(value: i32) -> Self {
        IntegerExpression::new(vec![Term::Num(value as i64)])
    }
}

impl From<&i32> for IntegerExpression {
    fn from(value: &i32) -> Self {
        IntegerExpression::new(vec![Term::Num(*value as i64)])
    }
}

impl From<i64> for IntegerExpression {
    fn from(value: i64) -> Self {
        IntegerExpression::new(vec![Term::Num(value)])
    }
}

impl From<&i64> for IntegerExpression {
    fn from(value: &i64) -> Self {
        IntegerExpression::new(vec![Term::Num(*value)])
    }
}

impl From<bool> for IntegerExpression {
    fn from(value: bool) -> Self {
        IntegerExpression::new(vec![Term::Num(value as i64)])
    }
}

impl From<&bool> for IntegerExpression {
    fn from(value: &bool) -> Self {
        IntegerExpression::new(vec![Term::Num(*value as i64)])
    }
}

impl Add<IntegerExpression> for usize {
    type Output = IntegerExpression;
    fn add(self, rhs: IntegerExpression) -> Self::Output {
        rhs + self
    }
}

impl Sub<IntegerExpression> for usize {
    type Output = IntegerExpression;
    fn sub(self, rhs: IntegerExpression) -> Self::Output {
        expr(self) - rhs
    }
}

impl Mul<IntegerExpression> for usize {
    type Output = IntegerExpression;
    fn mul(self, rhs: IntegerExpression) -> Self::Output {
        rhs * self
    }
}

impl Div<IntegerExpression> for usize {
    type Output = IntegerExpression;
    fn div(self, rhs: IntegerExpression) -> Self::Output {
        expr(self) / rhs
    }
}

impl Rem<IntegerExpression> for usize {
    type Output = IntegerExpression;
    fn rem(self, rhs: IntegerExpression) -> Self::Output {
        expr(self) % rhs
    }
}

impl BitAnd<IntegerExpression> for usize {
    type Output = IntegerExpression;
    fn bitand(self, rhs: IntegerExpression) -> Self::Output {
        rhs & self
    }
}

impl BitOr<IntegerExpression> for usize {
    type Output = IntegerExpression;
    fn bitor(self, rhs: IntegerExpression) -> Self::Output {
        rhs | self
    }
}

impl Add<IntegerExpression> for i32 {
    type Output = IntegerExpression;
    fn add(self, rhs: IntegerExpression) -> Self::Output {
        rhs + self
    }
}

impl Sub<IntegerExpression> for i32 {
    type Output = IntegerExpression;
    fn sub(self, rhs: IntegerExpression) -> Self::Output {
        expr(self) - rhs
    }
}

impl Mul<IntegerExpression> for i32 {
    type Output = IntegerExpression;
    fn mul(self, rhs: IntegerExpression) -> Self::Output {
        rhs * self
    }
}

impl Div<IntegerExpression> for i32 {
    type Output = IntegerExpression;
    fn div(self, rhs: IntegerExpression) -> Self::Output {
        expr(self) / rhs
    }
}

impl Rem<IntegerExpression> for i32 {
    type Output = IntegerExpression;
    fn rem(self, rhs: IntegerExpression) -> Self::Output {
        expr(self) % rhs
    }
}

impl BitAnd<IntegerExpression> for i32 {
    type Output = IntegerExpression;
    fn bitand(self, rhs: IntegerExpression) -> Self::Output {
        rhs & self
    }
}

impl BitOr<IntegerExpression> for i32 {
    type Output = IntegerExpression;
    fn bitor(self, rhs: IntegerExpression) -> Self::Output {
        rhs | self
    }
}

impl Neg for IntegerExpression {
    type Output = IntegerExpression;
    fn neg(self) -> Self::Output {
        self * -1
    }
}

/// True when `body` (a postfix token slice equal to some Add expression with
/// its trailing `Add` token removed) evaluates so that its first token — known
/// to be a `Num` — remains a standalone bottom-of-stack operand that the
/// trailing `Add` combines with the rest. Every non-leaf `Term` is binary, so a
/// stack simulation that tracks which entry is still the bare leading `Num`
/// suffices: the leading `Num` is absorbed the moment a binary op pops it.
fn leading_num_is_top_add_operand(body: &[Term]) -> bool {
    let mut bare: Vec<bool> = Vec::with_capacity(body.len());
    for (i, term) in body.iter().enumerate() {
        match term {
            Term::Num(_) | Term::Var(_) | Term::Coord(_) => bare.push(i == 0),
            _ => {
                // Binary operator: consumes the top two operands.
                if bare.len() < 2 {
                    return false;
                }
                bare.pop();
                bare.pop();
                bare.push(false);
            }
        }
    }
    bare.len() == 2 && bare[0]
}

impl<E: Into<IntegerExpression>> Add<E> for IntegerExpression {
    type Output = Self;
    fn add(self, rhs: E) -> Self::Output {
        let rhs = rhs.into();
        if rhs == 0 {
            return self;
        }
        if self == 0 {
            return rhs;
        }
        if self == rhs {
            return self * 2;
        }
        if let (Some(a), Some(b)) = (self.as_num(), rhs.as_num()) {
            return (a + b).into();
        }

        // Shortcut: if we're adding an integer to an Add expression whose
        // leading token is the top-level Add's constant operand, fold them:
        // ((...)+X)+Y -> (...+(X+Y)). The leading Num is only that operand when
        // it survives postfix evaluation as the bottom-most standalone value —
        // otherwise it is a Num buried inside the first subexpression (e.g. the
        // 11 in `(11*16) + rest`) and folding Y into it corrupts the value.
        if let Some(z) = rhs.as_num() {
            let self_terms = self.terms.read();
            if self_terms.last() == Some(&Term::Add)
                && let Some(&Term::Num(n)) = self_terms.first()
                && leading_num_is_top_add_operand(&self_terms[..self_terms.len() - 1])
                && let Some(folded) = n.checked_add(z)
            {
                let mut new_terms = self_terms.clone();
                new_terms[0] = Term::Num(folded);
                return IntegerExpression::new(new_terms);
            }
        }

        let mut terms = rhs.terms.read().clone();
        terms.extend(self.terms.read().iter().copied());
        terms.push(Term::Add);
        IntegerExpression::new(terms)
    }
}

impl<E: Into<IntegerExpression>> Sub<E> for IntegerExpression {
    type Output = Self;
    fn sub(self, rhs: E) -> Self::Output {
        let rhs = rhs.into();
        if rhs == 0 {
            return self;
        }
        if self == rhs {
            return 0.into();
        }
        if let (Some(a), Some(b)) = (self.as_num(), rhs.as_num()) {
            return (a - b).into();
        }
        let mut terms = rhs.terms.read().clone();
        terms.extend(self.terms.read().iter().copied());
        terms.push(Term::Sub);
        IntegerExpression::new(terms)
    }
}

impl<E: Into<IntegerExpression>> Mul<E> for IntegerExpression {
    type Output = Self;
    fn mul(self, rhs: E) -> Self::Output {
        let rhs = rhs.into();
        if rhs == 1 {
            return self;
        }
        if self == 1 {
            return rhs;
        }
        if rhs == 0 || self == 0 {
            return 0.into();
        }
        if let (Some(a), Some(b)) = (self.as_num(), rhs.as_num())
            && let Some(c) = a.checked_mul(b)
        {
            return c.into();
        }
        let mut terms = rhs.terms.read().clone();
        terms.extend(self.terms.read().iter().copied());
        terms.push(Term::Mul);
        IntegerExpression::new(terms)
    }
}

impl<E: Into<IntegerExpression>> Div<E> for IntegerExpression {
    type Output = Self;
    fn div(self, rhs: E) -> Self::Output {
        let rhs = rhs.into();
        if rhs == 1 {
            return self;
        }
        if self == rhs {
            return 1.into();
        }
        if self == 0 {
            return 0.into();
        }
        if let (Some(a), Some(b)) = (self.as_num(), rhs.as_num())
            && a % b == 0
            && let Some(c) = a.checked_div(b)
        {
            return c.into();
        }
        let mut terms = rhs.terms.read().clone();
        terms.extend(self.terms.read().iter().copied());
        terms.push(Term::Div);
        IntegerExpression::new(terms)
    }
}

impl<E: Into<IntegerExpression>> Rem<E> for IntegerExpression {
    type Output = Self;
    fn rem(self, rhs: E) -> Self::Output {
        let rhs = rhs.into();
        if rhs == 1 || rhs == self {
            return 0.into();
        }
        if let (Some(a), Some(b)) = (self.as_num(), rhs.as_num()) {
            return (a % b).into();
        }
        let mut terms = rhs.terms.read().clone();
        terms.extend(self.terms.read().iter().copied());
        terms.push(Term::Mod);
        IntegerExpression::new(terms)
    }
}

impl<E: Into<IntegerExpression>> BitAnd<E> for IntegerExpression {
    type Output = Self;
    fn bitand(self, rhs: E) -> Self::Output {
        let rhs = rhs.into();
        if rhs == 0 || self == 0 {
            return 0.into();
        }
        if rhs == 1 {
            return self;
        }
        if self == 1 {
            return rhs;
        }
        if let (Some(a), Some(b)) = (self.as_num(), rhs.as_num()) {
            return (a != 0 && b != 0).into();
        }
        let mut terms = rhs.terms.read().clone();
        terms.extend(self.terms.read().iter().copied());
        terms.push(Term::And);
        IntegerExpression::new(terms)
    }
}

impl<E: Into<IntegerExpression>> BitOr<E> for IntegerExpression {
    type Output = Self;
    fn bitor(self, rhs: E) -> Self::Output {
        let rhs = rhs.into();
        if rhs == 1 || self == 1 {
            return 1.into();
        }
        if let (Some(a), Some(b)) = (self.as_num(), rhs.as_num()) {
            return (a != 0 || b != 0).into();
        }
        let mut terms = rhs.terms.read().clone();
        terms.extend(self.terms.read().iter().copied());
        terms.push(Term::Or);
        IntegerExpression::new(terms)
    }
}

impl std::iter::Product for IntegerExpression {
    fn product<I: Iterator<Item = IntegerExpression>>(mut iter: I) -> Self {
        // Empty product is the multiplicative identity, 1 — not 0. Returning
        // 0 here breaks rank-0 tensors: every `shape.iter().product()` call
        // site treats this as `numel`, and a `numel=0` rank-0 tensor reduces
        // to an invalid CUDA grid (0 blocks) and a nonsensical buffer size.
        let Some(mut p) = iter.next() else {
            return 1.into();
        };
        for n in iter {
            p *= n;
        }
        p
    }
}

impl std::iter::Sum for IntegerExpression {
    fn sum<I: Iterator<Item = IntegerExpression>>(mut iter: I) -> Self {
        let Some(mut p) = iter.next() else {
            return 0.into();
        };
        for n in iter {
            p += n;
        }
        p
    }
}

impl<E: Into<IntegerExpression>> AddAssign<E> for IntegerExpression {
    fn add_assign(&mut self, rhs: E) {
        *self = *self + rhs;
    }
}

impl<E: Into<IntegerExpression>> SubAssign<E> for IntegerExpression {
    fn sub_assign(&mut self, rhs: E) {
        *self = *self - rhs;
    }
}

impl<E: Into<IntegerExpression>> MulAssign<E> for IntegerExpression {
    fn mul_assign(&mut self, rhs: E) {
        *self = *self * rhs;
    }
}

impl<E: Into<IntegerExpression>> DivAssign<E> for IntegerExpression {
    fn div_assign(&mut self, rhs: E) {
        *self = *self / rhs;
    }
}

impl<E: Into<IntegerExpression>> RemAssign<E> for IntegerExpression {
    fn rem_assign(&mut self, rhs: E) {
        *self = *self % rhs;
    }
}

impl<E: Into<IntegerExpression>> BitAndAssign<E> for IntegerExpression {
    fn bitand_assign(&mut self, rhs: E) {
        *self = *self & rhs;
    }
}

impl<E: Into<IntegerExpression>> BitOrAssign<E> for IntegerExpression {
    fn bitor_assign(&mut self, rhs: E) {
        *self = *self | rhs;
    }
}

#[tracing::instrument(skip_all)]
fn egglog_simplify(e: IntegerExpression) -> IntegerExpression {
    let cache = SIMPLIFY_CACHE.get_or_init(|| {
        Mutex::new(LruCache::<IntegerExpression, IntegerExpression>::new(
            NonZeroUsize::new(MAX_CACHED_SIMPLIFICATIONS).unwrap(),
        ))
    });

    if let Some(out) = cache.lock().unwrap().get(&e).copied() {
        return out;
    }
    let expr = e.to_egglog();
    let mut program = String::new();
    program.push_str(&egglog_utils::base::base_expression_egglog());
    program.push('\n');
    program.push_str(&egglog_utils::base::base_cleanup_egglog());
    program.push('\n');
    program.push_str(&format!("(let expr_root {expr})\n"));
    program.push_str(
        "(run-schedule
            (repeat 5 expr)
            (saturate base_cleanup)
            (saturate cleanup)
        )",
    );
    let mut egraph = egglog::EGraph::default();
    let commands = egraph
        .parser
        .get_program_from_string(None, &program)
        .unwrap();
    egraph.run_program(commands).unwrap();
    let (sort, value) = egraph.eval_expr(&var!("expr_root")).unwrap();
    let serialized = SerializedEGraph::new(&egraph, vec![(sort, value)]);
    let simplified = serialized.eclasses[serialized.roots.first().unwrap()]
        .1
        .iter()
        .map(|root| extract_expr(&serialized, root, &mut FxHashMap::default()).unwrap_or(e))
        .min_by_key(|e| e.len())
        .unwrap();
    cache.lock().unwrap().push(e, simplified);
    simplified
}

#[tracing::instrument(skip_all)]
fn egglog_simplify_with_intervals(
    e: IntegerExpression,
    intervals: &DynDimIntervals,
) -> IntegerExpression {
    let key = IntervalSimplifyKey {
        expr: e,
        intervals: canonical_intervals(intervals),
    };
    let cache = INTERVAL_SIMPLIFY_CACHE.get_or_init(|| {
        Mutex::new(LruCache::<IntervalSimplifyKey, IntegerExpression>::new(
            NonZeroUsize::new(MAX_CACHED_SIMPLIFICATIONS).unwrap(),
        ))
    });

    if let Some(out) = cache.lock().unwrap().get(&key).copied() {
        return out;
    }

    let expr = e.to_egglog();
    let interval_facts =
        egglog_utils::base::interval_facts_egglog(intervals, e.to_symbols().into_iter());
    let mut program = String::new();
    program.push_str(&egglog_utils::base::base_expression_egglog_with_intervals());
    program.push('\n');
    program.push_str(&egglog_utils::base::base_cleanup_egglog());
    program.push('\n');
    program.push_str(&interval_facts);
    program.push('\n');
    program.push_str(&format!("(let expr_root {expr})\n"));
    program.push_str(
        "(run-schedule
            (repeat 5 (seq expr interval_expr))
            (saturate base_cleanup)
            (saturate cleanup)
        )",
    );
    let mut egraph = egglog::EGraph::default();
    let commands = egraph
        .parser
        .get_program_from_string(None, &program)
        .unwrap();
    egraph.run_program(commands).unwrap();
    let (sort, value) = egraph.eval_expr(&var!("expr_root")).unwrap();
    let serialized = SerializedEGraph::new(&egraph, vec![(sort, value)]);
    let simplified = serialized.eclasses[serialized.roots.first().unwrap()]
        .1
        .iter()
        .map(|root| extract_expr(&serialized, root, &mut FxHashMap::default()).unwrap_or(e))
        .min_by_key(|e| e.len())
        .unwrap();
    cache.lock().unwrap().push(key, simplified);
    simplified
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn test_empty_product_is_one() {
        // The empty product (e.g. for a rank-0 tensor's shape) must be the
        // multiplicative identity, 1 — not 0. cuda_lite and other kernel
        // emitters use `shape.iter().product()` to compute `numel`, and a
        // rank-0 tensor has 1 element. Returning 0 here would yield a CUDA
        // launch with grid=(0, 1, 1) and crash at runtime.
        let empty: Vec<IntegerExpression> = vec![];
        assert_eq!(
            empty.into_iter().product::<IntegerExpression>(),
            IntegerExpression::from(1)
        );
    }

    #[test]
    fn test_empty_sum_is_zero() {
        // Sanity check the additive identity stays 0 (it always was).
        let empty: Vec<IntegerExpression> = vec![];
        assert_eq!(
            empty.into_iter().sum::<IntegerExpression>(),
            IntegerExpression::from(0)
        );
    }

    #[test]
    fn test_basic_simplifications() {
        let x = expr('x');
        let a = expr('a');
        // Identity operations simplify away
        assert_eq!(((a * 1) + 0) / 1 + (1 - 1), a);
        // Evaluation after simplification
        let n = (x + (256 - (x % 256))).simplify();
        assert_eq!(
            n.exec(
                &[(crate::shape::Symbol::from('x'), 767)]
                    .into_iter()
                    .collect()
            )
            .unwrap(),
            768
        );
    }

    #[test]
    fn test_merge_dim_simplifications() {
        assert!((((expr('z') / 3) * 3) + (expr('z') % 3)).simplify().len() == 1);
    }

    #[test]
    fn test_symbolic_factor_division() {
        // `div-mul-var-self`: a product divided by one of its symbolic
        // factors, in either operand order -- the split of a merged extent
        let (h, w, c) = (expr('h'), expr('w'), expr('c'));
        assert_eq!(((h * w) / w).simplify(), h);
        assert_eq!(((w * h) / w).simplify(), h);
        assert_eq!(((h * w * c) / c).simplify(), (h * w).simplify());
        assert!(
            (((h * w) / w) * w)
                .simplify()
                .egglog_equal((h * w).simplify())
        );
        // `div-mul-common-factor`: literal cofactors of a shared factor
        assert_eq!(((w * 4) / (w * 2)).simplify(), expr(2));
        // `div-mul-num-divisor`: a literal dividing the literal cofactor
        assert!(((h * 4) / 2).simplify().egglog_equal((h * 2).simplify()));
    }

    #[test]
    fn test_const_remainder_div_mod_simplifications() {
        let z = expr('z');

        assert_eq!((expr(5) / 6).simplify(), expr(0));
        assert_eq!((expr(5) % 6).simplify(), expr(5));
        // `/` and `%` truncate: these hold for a nonnegative `z` only.
        let nonnegative = [(crate::shape::Symbol::from('z'), DimInterval::new(0, 100))]
            .into_iter()
            .collect();
        assert_eq!(((z * 6 + 5) / 6).simplify_with_intervals(&nonnegative), z);
        assert_eq!(
            ((z * 6 + 5) % 6).simplify_with_intervals(&nonnegative),
            expr(5)
        );
        assert_eq!(((z * 6 + 5) / 6).simplify(), (z * 6 + 5) / 6);
        assert_eq!(
            (((z * 6 + 5) / 6) * 6 + ((z * 6 + 5) % 6)).simplify(),
            z * 6 + 5
        );
    }

    #[test]
    fn test_interval_simplifications() {
        let s = expr('s');
        let intervals = [(crate::shape::Symbol::from('s'), DimInterval::new(0, 127))]
            .into_iter()
            .collect();

        assert_eq!((s % 128).simplify_with_intervals(&intervals), s);
        assert_eq!((s / 128).simplify_with_intervals(&intervals), expr(0));
        assert_eq!(s.lt(128).simplify_with_intervals(&intervals), expr(1));
        assert_eq!(s.gte(128).simplify_with_intervals(&intervals), expr(0));
        assert_eq!(s.min(128).simplify_with_intervals(&intervals), s);
    }

    /// `/` and `%` truncate, so `(x*n + r) / n = x` and `(x*n + r) % n = r`
    /// (for `0 <= r < n`) hold for a nonnegative `x` only: at `x = -1`,
    /// `n = 4`, `r = 1` they are 0 and -3, not -1 and 1.
    #[test]
    fn a_multiple_plus_a_remainder_divides_back_only_when_nonnegative() {
        let s = expr('s');
        let dividend = s * 4 + 1;
        assert!(!(dividend / 4).egglog_equal(s));
        assert!(!(dividend % 4).egglog_equal(1));
        assert_eq!((dividend % 4).simplify(), dividend % 4);

        let nonnegative = [(crate::shape::Symbol::from('s'), DimInterval::new(0, 10))]
            .into_iter()
            .collect();
        assert_eq!((dividend / 4).simplify_with_intervals(&nonnegative), s);
        assert_eq!(
            (dividend % 4).simplify_with_intervals(&nonnegative),
            expr(1)
        );
    }

    /// `a/b + c = (a + c*b)/b` under truncation only when both dividends
    /// lie on one side of zero: at `a = -1`, `b = 2`, `c = 1` the left is 1
    /// and the right 0.
    #[test]
    fn a_quotient_absorbs_an_addend_only_over_nonnegative_dividends() {
        let a = expr('a');
        assert!(!((a / 2) + 1).egglog_equal((a + 2) / 2));

        let mut facts = crate::shape::DimFacts::default();
        facts.bound(crate::shape::Symbol::from('a'), 0, 10);
        assert!(((a / 2) + 1).egglog_equal_under((a + 2) / 2, &facts));
    }

    #[test]
    fn test_add_num_does_not_fold_into_nested_num() {
        // Regression: adding an integer to `(a*b) + rest` must not fold the
        // integer into the `a` of the multiplication. `(11*16) + 15` is 191,
        // not `11*(16+15) = 341`. The Add fast-path used to fold into the
        // leading Num token regardless of whether it was a top-level operand.
        let empty = FxHashMap::default();
        // (11*16) + 15 must be 191, not 11*(16+15) = 341.
        assert_eq!((expr(11) * 16 + 15).exec(&empty), Some(191));
        // A symbolic chain `(s*384 + (11*16)) + 15` must keep the constant 191.
        let s = expr('s');
        let chain = (s * 384 + expr(11) * 16) + 15;
        assert_eq!(chain.substitute('s', 2).exec(&empty), Some(768 + 191));
    }

    #[test]
    fn test_singleton_interval_substitutes_dynamic_var() {
        let s = expr('s');
        let intervals = [(crate::shape::Symbol::from('s'), DimInterval::new(1, 1))]
            .into_iter()
            .collect();

        assert_eq!((s + 127).simplify_with_intervals(&intervals), expr(128));
        assert_eq!((s.lt(2)).simplify_with_intervals(&intervals), expr(1));
    }

    #[test]
    fn test_interval_simplification_requires_proof() {
        let s = expr('s');
        let intervals = [(crate::shape::Symbol::from('s'), DimInterval::new(0, 256))]
            .into_iter()
            .collect();

        assert_ne!((s % 128).simplify_with_intervals(&intervals), s);
        assert_ne!(s.lt(128).simplify_with_intervals(&intervals), expr(1));
    }

    #[test]
    fn test_lt_mod_shortcut_requires_literal_bound() {
        let z = expr('z');
        let range = expr(651) / 4; // 162
        let upper = expr(1) + (expr(643) / 4); // 161, but not a literal expression
        let mask = (z % range).lt(upper);

        assert_eq!(mask.exec_single_var_checked(160), Some(1));
        assert_eq!(mask.exec_single_var_checked(161), Some(0));
    }

    #[test]
    fn test_ceil_div_checked_zero_divisor_returns_none() {
        let x = expr('x');
        assert_eq!(x.ceil_div(0).exec_single_var_checked(5), None);
        assert_eq!(expr(0).ceil_div(0).exec_single_var_checked(0), None);
    }

    #[test]
    fn test_ceil_div_checked_overflow_returns_none() {
        let min = IntegerExpression::from(i64::MIN);
        assert_eq!(min.ceil_div(-1i64).exec_single_var_checked(0), None);
    }

    #[test]
    fn test_ceil_div_checked_matches_unchecked() {
        let x = expr('x');
        for (n, d, want) in [(0usize, 3usize, 0usize), (5, 3, 2), (6, 3, 2), (1, 3, 1)] {
            let e = x.ceil_div(d);
            assert_eq!(e.exec_single_var_checked(n), Some(want));
            assert_eq!(e.exec_single_var(n), want);
        }
    }

    #[test]
    fn test_substitution() {
        let x = expr('x');
        let new = (x - 255).substitute('x', x / 2).simplify();
        assert_eq!(new.len(), 5);
    }

    #[test]
    fn test_group_terms() {
        let s = expr('s');
        let expr = (s * ((s - 4) + 1)) + (((s + 1) * ((s - 4) + 1)) - (s * ((s - 4) + 1)));
        assert_eq!(expr.simplify().len(), 7);
    }

    #[test]
    fn test_egglog_equality() {
        let a = expr('a');
        let b = expr('b');
        assert!((a + (b - a)).egglog_equal(b));
        assert!(!(a + 1).egglog_equal(a + 2));
    }

    #[test]
    fn test_simplify() {
        let (z, w, h, s) = (expr('z'), expr('w'), expr('h'), expr('s'));
        // Nested divisions of a nonnegative dividend combine:
        // ((((w + 3) / 2) + 2) / 2) -> (w + 7) / 4. `/` truncates, so a
        // negative `w` breaks it (at w = -4 the left is 1, the right 0).
        let nonnegative = [(crate::shape::Symbol::from('w'), DimInterval::new(0, 1000))]
            .into_iter()
            .collect();
        assert_eq!(
            ((((w + 3) / 2) + 2) / 2).simplify_with_intervals(&nonnegative),
            (w + 7) / 4
        );
        assert!(!((((w + 3) / 2) + 2) / 2).egglog_equal((w + 7) / 4));
        // Complex division simplification. Its divisors' `-5` addends
        // cannot move into the quotients (`/` truncates: x/2 - 5 is not
        // (x - 10)/2 at x = 3); the nested halvings combine.
        let o = (z
            / ((-5 + (((((-5 + ((((((w + 153) / 2) / 2) / 2) / 2) / 2)) * 4) + 9) / 2) / 2))
                * (-5 + (((9 + (4 * (-5 + ((((((153 + h) / 2) / 2) / 2) / 2) / 2)))) / 2) / 2))))
            % 64;
        let simplified = o.simplify();
        assert!(simplified.len() <= 35, "{simplified}");
        for (z, w, h) in [(0, 0, 0), (7, 100, 300), (1000, 5000, 77), (63, 2000, 2000)] {
            let values = [('z', z), ('w', w), ('h', h)]
                .into_iter()
                .map(|(name, value)| (crate::shape::Symbol::from(name), value))
                .collect();
            assert_eq!(
                simplified.exec(&values),
                o.exec(&values),
                "at {z}, {w}, {h}"
            );
        }
        // // Mul-div simplification
        // let x = z % (((((153 + h) / 8) + -31) * ((((w + 153) / 8) + -31) / 16)) * 64);
        // assert!(x.simplify().len() < 15);
        // Like-term combining: 1+s+8+s+12+s+1+s+3+s+8+s+3+s+11+s+15+s+8+s+19 -> 10*s + 89
        let x: IntegerExpression =
            (((((((((((((((((((1 + s) + 8) + s) + 12) + s) + 1) + s) + 3) + s) + 8) + s)
                + 3)
                + s)
                + 11)
                + s)
                + 15)
                + s)
                + 8)
                + s)
                + 19;
        assert!(x.simplify().egglog_equal((s * 10) + 89));
    }

    #[test]
    fn test_no_explode() {
        // This expression previously caused e-graph explosion with naive associativity rules
        let x: IntegerExpression = 1 + ((8 / expr(32)) + 27);
        x.simplify();
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(10))]
        #[test]
        fn test_simplify_preserves_eval(x_val in 0usize..100, y_val in 0usize..100, z_val in 0usize..100) {
            let (x, y, z) = (expr('x'), expr('y'), expr('z'));
            // Simplification preserves evaluation
            let expr = ((x + 3) * 2) - (x * 2) + (y % 5);
            let env = [(crate::shape::Symbol::from('x'), x_val), (crate::shape::Symbol::from('y'), y_val)].into_iter().collect();
            assert_eq!(expr.exec(&env).unwrap(), expr.simplify().exec(&env).unwrap());
            // Substitution + simplification preserves evaluation
            let expr = (x + y) * (y - x);
            let substituted = expr.substitute('x', z + 1).substitute('y', z - 1);
            let env = [(crate::shape::Symbol::from('z'), z_val)].into_iter().collect();
            assert_eq!(substituted.exec(&env).unwrap(), substituted.simplify().exec(&env).unwrap());
        }
    }

    #[test]
    fn test_hash_consing() {
        // Creating identical expressions should return the same underlying storage
        // Use unique variable names to avoid interference from other tests
        // A fresh interned symbol cannot collide by construction —
        // replaces the old private-use-area char trick (Symbol landing).
        let unique_var = crate::shape::Symbol::fresh("hashcons_probe");

        // Create expression with unique var + 42
        let x1 = expr(unique_var) + 42;

        // Create the same expression again - should reuse storage
        let x2 = expr(unique_var) + 42;

        // The expressions should be equal
        assert_eq!(x1, x2);

        // They should share the same GenerationalBox (same id)
        // This is the key test for hash consing - identical terms = same box
        assert_eq!(
            x1.terms.id(),
            x2.terms.id(),
            "Hash consing failed: identical expressions should share storage"
        );

        // Different expression should create new entry
        let unique_var2 = crate::shape::Symbol::fresh("hashcons_probe");
        let y = expr(unique_var2) + 43;
        assert_ne!(
            x1.terms.id(),
            y.terms.id(),
            "Different expressions should have different storage"
        );
    }
}
