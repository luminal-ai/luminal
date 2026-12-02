//! Facts about a program's dimensions that hold on every call: each
//! dimension's range, and conditions the program's author (or the framework
//! that traced it) guarantees, such as PyTorch's `n <= s` for a slice it
//! traced under that assumption.
//!
//! A fact is stated, never derived: whoever builds the graph records what
//! its source guarantees, and expressions are compared under those facts in
//! egglog ([`IntegerExpression::egglog_equal_under`]). A frontend does not
//! simplify an expression by a fact itself. Facts are not checked when the
//! program runs; the source that states them is responsible for them.

use std::fmt::Write;

use super::{DimInterval, DynDimIntervals, IntegerExpression, Symbol};
use crate::egglog_utils;

/// The facts a program's dimensions satisfy on every call.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DimFacts {
    /// Each dimension's range, where one is known.
    pub intervals: DynDimIntervals,
    /// Conditions that hold, each a 1-or-0 expression asserted to be 1: a
    /// comparison (`gte`, `lt`), or a product of them (their conjunction).
    pub conditions: Vec<IntegerExpression>,
}

impl DimFacts {
    pub fn is_empty(&self) -> bool {
        self.intervals.is_empty() && self.conditions.is_empty()
    }

    /// `symbol` lies in `[min, max]`. A second range for one symbol keeps
    /// what both say.
    pub fn bound(&mut self, symbol: Symbol, min: i64, max: i64) {
        let interval = match self.intervals.get(&symbol) {
            Some(known) => DimInterval::new(known.min.max(min), known.max.min(max)),
            None => DimInterval::new(min, max),
        };
        self.intervals.insert(symbol, interval);
    }

    /// `condition` (a 1-or-0 expression) is 1 on every call.
    pub fn assume(&mut self, condition: IntegerExpression) {
        if condition.as_num() != Some(1) && !self.conditions.contains(&condition) {
            self.conditions.push(condition);
        }
    }

    /// The facts as egglog commands over the base expression program: the
    /// interval of every symbol `vars` or a condition names, and each
    /// condition unioned with 1.
    pub(crate) fn egglog(&self, vars: impl IntoIterator<Item = Symbol>) -> String {
        let named = self.conditions.iter().flat_map(|c| c.to_symbols());
        let mut text = egglog_utils::base::interval_facts_egglog(
            &self.intervals,
            vars.into_iter().chain(named),
        );
        for condition in &self.conditions {
            writeln!(text, "(union {} (MNum 1))", condition.to_egglog()).unwrap();
        }
        text
    }
}

/// The rules that read conditions asserted to be 1. They fire only on terms
/// already present, so they add no expressions of their own beyond the
/// unions:
/// - a product of comparisons that is 1 has each comparison 1;
/// - `a >= b` makes `max(a, b)` be `a` and `min(a, b)` be `b`, and `a < b`
///   the reverse, in either argument order;
/// - `a >= b` and `b >= a` together make `a` be `b`.
pub(crate) fn fact_rules_egglog() -> &'static str {
    r#"
(ruleset facts)
(relation bool-valued (IntExpr))
(rule ((= ?e (MGte ?a ?b))) ((bool-valued ?e)) :ruleset facts)
(rule ((= ?e (MLt ?a ?b))) ((bool-valued ?e)) :ruleset facts)
(rule ((= ?e (MMul ?p ?q)) (bool-valued ?p) (bool-valued ?q)) ((bool-valued ?e)) :ruleset facts)
(rule ((= (MNum 1) (MMul ?p ?q)) (bool-valued ?p) (bool-valued ?q))
      ((union ?p (MNum 1)) (union ?q (MNum 1))) :ruleset facts)
(rule ((= (MNum 1) (MGte ?a ?b)) (= (MNum 1) (MGte ?b ?a))) ((union ?a ?b)) :ruleset facts)
(rule ((= (MNum 1) (MGte ?a ?b)) (= ?m (MMax ?a ?b))) ((union ?m ?a)) :ruleset facts)
(rule ((= (MNum 1) (MGte ?a ?b)) (= ?m (MMax ?b ?a))) ((union ?m ?a)) :ruleset facts)
(rule ((= (MNum 1) (MGte ?a ?b)) (= ?m (MMin ?a ?b))) ((union ?m ?b)) :ruleset facts)
(rule ((= (MNum 1) (MGte ?a ?b)) (= ?m (MMin ?b ?a))) ((union ?m ?b)) :ruleset facts)
(rule ((= (MNum 1) (MLt ?a ?b)) (= ?m (MMax ?a ?b))) ((union ?m ?b)) :ruleset facts)
(rule ((= (MNum 1) (MLt ?a ?b)) (= ?m (MMax ?b ?a))) ((union ?m ?b)) :ruleset facts)
(rule ((= (MNum 1) (MLt ?a ?b)) (= ?m (MMin ?a ?b))) ((union ?m ?a)) :ruleset facts)
(rule ((= (MNum 1) (MLt ?a ?b)) (= ?m (MMin ?b ?a))) ((union ?m ?a)) :ruleset facts)
"#
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::IntExpr;

    fn sym(name: char) -> Symbol {
        Symbol::from(name)
    }

    /// A stride torch spells `7 * max(1, u)` is `7 * u` once `u >= 2` is a
    /// fact, and not without it.
    #[test]
    fn an_interval_decides_a_max() {
        let u = IntExpr::from('u');
        let torch = IntExpr::from(7) * IntExpr::from(1).max(u);
        let dense = IntExpr::from(7) * u;
        assert!(!torch.egglog_equal(dense));
        let mut facts = DimFacts::default();
        facts.bound(sym('u'), 2, 6);
        assert!(torch.egglog_equal_under(dense, &facts));
    }

    /// `min(s, n)` is `n` once torch asserts that it is, as it does for a
    /// slice `x[:n]` of an unbacked axis of `s` elements.
    #[test]
    fn an_asserted_equality_is_a_fact() {
        let (s, n) = (IntExpr::from('s'), IntExpr::from('n'));
        let clamped = s.min(n);
        assert!(!clamped.egglog_equal(n));
        let mut facts = DimFacts::default();
        // `Eq(Min(s, n), n)` reads as `(min >= n) * (n >= min)`.
        facts.assume(clamped.gte(n) * n.gte(clamped));
        assert!(clamped.egglog_equal_under(n, &facts));
    }

    /// `n <= s` alone decides `min(s, n)` in either argument order.
    #[test]
    fn an_inequality_decides_a_min() {
        let (s, n) = (IntExpr::from('s'), IntExpr::from('n'));
        let mut facts = DimFacts::default();
        facts.assume(s.gte(n));
        assert!(s.min(n).egglog_equal_under(n, &facts));
        assert!(n.min(s).egglog_equal_under(n, &facts));
        assert!(!s.min(n).egglog_equal_under(s, &facts));
    }
}
