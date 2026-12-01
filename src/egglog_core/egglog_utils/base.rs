use std::sync::LazyLock;

use super::api::*;
use crate::shape::{self, ToShape};
use rustc_hash::FxHashSet;

// ---- Sort classes (pub const) ----

pub const IR: SortClass = SortClass::new("IR");
pub const OP_KIND: SortClass = SortClass::new("OpKind");
pub const ILIST: SortClass = SortClass::new("IList");
pub const EXPRESSION: SortClass = SortClass::new("IntExpr");
pub const ELIST: SortClass = SortClass::new("EList");
pub const DTYPE: SortClass = SortClass::new("DType");
pub const I64: SortClass = SortClass::new("i64");
pub const F64: SortClass = SortClass::new("f64");
pub const BOOL: SortClass = SortClass::new("bool");
pub const STRING: SortClass = SortClass::new("String");

pub static SORTS: LazyLock<BaseSorts> = LazyLock::new(BaseSorts::new);

// ---- Egglog primitive operations ----

pub fn padd(a: Term, b: Term) -> Term {
    app(&SORTS.p_add, vec![a, b])
}
pub fn psub(a: Term, b: Term) -> Term {
    app(&SORTS.p_sub, vec![a, b])
}
pub fn pmul(a: Term, b: Term) -> Term {
    app(&SORTS.p_mul, vec![a, b])
}
pub fn pdiv(a: Term, b: Term) -> Term {
    app(&SORTS.p_div, vec![a, b])
}
pub fn pmod(a: Term, b: Term) -> Term {
    app(&SORTS.p_mod, vec![a, b])
}
pub fn pmax(a: Term, b: Term) -> Term {
    app(&SORTS.p_max, vec![a, b])
}
pub fn pmin(a: Term, b: Term) -> Term {
    app(&SORTS.p_min, vec![a, b])
}
pub fn pand(a: Term, b: Term) -> Term {
    app(&SORTS.p_and, vec![a, b])
}
pub fn plt(a: Term, b: Term) -> Term {
    app(&SORTS.p_lt, vec![a, b])
}
pub fn pgte(a: Term, b: Term) -> Term {
    app(&SORTS.p_gte, vec![a, b])
}
pub fn peq(a: Term, b: Term) -> Term {
    eq(a, b)
}
pub fn pneq(a: Term, b: Term) -> Term {
    neq(a, b)
}
pub fn interval_lower(e: Term) -> Term {
    app(&func("lower", &["expr"]), vec![e])
}
pub fn interval_upper(e: Term) -> Term {
    app(&func("upper", &["expr"]), vec![e])
}

// ---- Egglog function applications ----

pub fn len_f(l: Term) -> Term {
    app(&SORTS.f_len, vec![l])
}
pub fn nth_f(l: Term, i: Term) -> Term {
    app(&SORTS.f_nth, vec![l, i])
}
pub fn nelem_f(l: Term) -> Term {
    app(&SORTS.f_nelem, vec![l])
}

// ---- IntExpr term constructors ----

pub fn num(val: Term) -> Term {
    SORTS.m_num.call(("n", val))
}
pub fn iter() -> Term {
    SORTS.m_iter.call(())
}
pub fn mvar(name: Term) -> Term {
    SORTS.m_var.call(("name", name))
}
pub fn add(a: Term, b: Term) -> Term {
    SORTS.m_add.call([("a", a), ("b", b)])
}
pub fn sub(a: Term, b: Term) -> Term {
    SORTS.m_sub.call([("a", a), ("b", b)])
}
pub fn mul(a: Term, b: Term) -> Term {
    SORTS.m_mul.call([("a", a), ("b", b)])
}
pub fn ceildiv(a: Term, b: Term) -> Term {
    SORTS.m_ceildiv.call([("a", a), ("b", b)])
}
pub fn div(a: Term, b: Term) -> Term {
    SORTS.m_div.call([("a", a), ("b", b)])
}
pub fn modd(a: Term, b: Term) -> Term {
    SORTS.m_mod.call([("a", a), ("b", b)])
}
pub fn min(a: Term, b: Term) -> Term {
    SORTS.m_min.call([("a", a), ("b", b)])
}
pub fn max(a: Term, b: Term) -> Term {
    SORTS.m_max.call([("a", a), ("b", b)])
}
pub fn and(a: Term, b: Term) -> Term {
    SORTS.m_and.call([("a", a), ("b", b)])
}
pub fn or(a: Term, b: Term) -> Term {
    SORTS.m_or.call([("a", a), ("b", b)])
}
pub fn gte(a: Term, b: Term) -> Term {
    SORTS.m_gte.call([("a", a), ("b", b)])
}
pub fn lt(a: Term, b: Term) -> Term {
    SORTS.m_lt.call([("a", a), ("b", b)])
}
pub fn floorto(a: Term, b: Term) -> Term {
    SORTS.m_floorto.call([("a", a), ("b", b)])
}
pub fn replace(x: Term, from: Term, to: Term) -> Term {
    SORTS.m_replace.call([("x", x), ("from", from), ("to", to)])
}

// ---- EList term constructors ----

pub fn cons(head: Term, tail: Term) -> Term {
    SORTS.e_cons.call([("head", head), ("tail", tail)])
}
pub fn nil() -> Term {
    SORTS.e_nil.call(())
}
pub fn replace_list(list: Term, from: Term, to: Term) -> Term {
    SORTS
        .m_replace_list
        .call([("list", list), ("from", from), ("to", to)])
}
pub fn replace_nth(list: Term, to: Term, ind: Term) -> Term {
    SORTS
        .replace_nth_from_end
        .call([("list", list), ("to", to), ("ind", ind)])
}
pub fn remove_nth(list: Term, ind: Term) -> Term {
    SORTS
        .remove_nth_from_end
        .call([("list", list), ("ind", ind)])
}
pub fn rowmajor(list: Term) -> Term {
    SORTS.row_major.call(("list", list))
}

// ---- Conversions from shape types to egglog terms ----

/// Convert a shape `IntExpr` into an egglog `Term`.
pub fn expr_to_term(expr: &shape::IntExpr) -> Term {
    let mut stack = Vec::new();
    for term in expr.terms.read().iter() {
        let t = match term {
            shape::Term::Num(n) => num(i64(*n)),
            shape::Term::Var(c) => mvar(str(&c.to_string())),
            // Coordinate atoms ride the String M-var namespace as "#k" —
            // single-char Var names can never collide (P1, 2026-08-07).
            shape::Term::Coord(k) => mvar(str(&format!("#{k}"))),
            op => {
                let a = stack.pop().unwrap();
                let b = stack.pop().unwrap();
                match op {
                    shape::Term::Add => add(a, b),
                    shape::Term::Sub => sub(a, b),
                    shape::Term::Mul => mul(a, b),
                    shape::Term::Div => div(a, b),
                    shape::Term::CeilDiv => ceildiv(a, b),
                    shape::Term::Mod => modd(a, b),
                    shape::Term::Min => min(a, b),
                    shape::Term::Max => max(a, b),
                    shape::Term::And => and(a, b),
                    shape::Term::Or => or(a, b),
                    shape::Term::Gte => gte(a, b),
                    shape::Term::Lt => lt(a, b),
                    _ => unreachable!(),
                }
            }
        };
        stack.push(t);
    }
    stack.pop().unwrap()
}

/// Convert a shape (anything implementing `ToShape`) into an egglog `EList` term.
pub fn shape_to_elist(shape: impl ToShape) -> Term {
    shape
        .to_shape()
        .iter()
        .rev()
        .fold(nil(), |acc, expr| cons(expr_to_term(expr), acc))
}

/// All sort classes, sort definitions, and convenience term constructors
/// for the base IntExpr/EList/DType egglog types.
pub struct BaseSorts {
    // IntExpr variants
    pub m_num: SortDef,
    pub m_iter: SortDef,
    pub m_var: SortDef,
    pub m_add: SortDef,
    pub m_sub: SortDef,
    pub m_mul: SortDef,
    pub m_ceildiv: SortDef,
    pub m_div: SortDef,
    pub m_mod: SortDef,
    pub m_min: SortDef,
    pub m_max: SortDef,
    pub m_and: SortDef,
    pub m_or: SortDef,
    pub m_gte: SortDef,
    pub m_lt: SortDef,
    pub m_floorto: SortDef,
    pub m_replace: SortDef,

    // EList variants
    pub e_cons: SortDef,
    pub e_nil: SortDef,
    pub m_replace_list: SortDef,
    pub replace_nth_from_end: SortDef,
    pub remove_nth_from_end: SortDef,
    pub row_major: SortDef,

    // DType variants
    pub f32_dt: SortDef,
    pub f64_dt: SortDef,
    pub f16_dt: SortDef,
    pub bf16_dt: SortDef,
    pub int_dt: SortDef,
    /// Egglog sort for `DType::I64`. Named `"Int64"` (not `"I64"`) to avoid
    /// shadowing egglog's built-in `I64` primitive sort.
    pub int64_dt: SortDef,
    pub uint64_dt: SortDef,
    pub bool_dt: SortDef,
    pub f4e2m1_dt: SortDef,
    pub f8e4m3fn_dt: SortDef,
    pub f8e4m3fnuz_dt: SortDef,
    pub f8e5m2_dt: SortDef,
    pub f8e5m2fnuz_dt: SortDef,
    pub f8ue8m0_dt: SortDef,
    pub i4_dt: SortDef,
    pub u4_dt: SortDef,
    pub i8_dt: SortDef,
    pub u8_dt: SortDef,
    pub i16_dt: SortDef,
    pub u16_dt: SortDef,
    pub tf32_dt: SortDef,
    pub f6e2m3_dt: SortDef,
    pub f6e3m2_dt: SortDef,
    // Egglog builtin primitives (for term construction only)
    pub p_add: SortDef,
    pub p_sub: SortDef,
    pub p_mul: SortDef,
    pub p_div: SortDef,
    pub p_mod: SortDef,
    pub p_max: SortDef,
    pub p_min: SortDef,
    pub p_and: SortDef,
    pub p_lt: SortDef,
    pub p_gte: SortDef,

    // Egglog function defs (for term construction only)
    pub f_len: SortDef,
    pub f_nth: SortDef,
    pub f_nelem: SortDef,
}

impl Default for BaseSorts {
    fn default() -> Self {
        Self::new()
    }
}

impl BaseSorts {
    pub fn new() -> Self {
        Self {
            m_num: sort(EXPRESSION, "MNum", &[("n", I64)]),
            m_iter: sort(EXPRESSION, "MIter", &[]),
            m_var: sort(EXPRESSION, "MVar", &[("name", STRING)]),
            m_add: sort(EXPRESSION, "MAdd", &[("a", EXPRESSION), ("b", EXPRESSION)]),
            m_sub: sort(EXPRESSION, "MSub", &[("a", EXPRESSION), ("b", EXPRESSION)]),
            m_mul: sort(EXPRESSION, "MMul", &[("a", EXPRESSION), ("b", EXPRESSION)]),
            m_ceildiv: sort(
                EXPRESSION,
                "MCeilDiv",
                &[("a", EXPRESSION), ("b", EXPRESSION)],
            ),
            m_div: sort(EXPRESSION, "MDiv", &[("a", EXPRESSION), ("b", EXPRESSION)]),
            m_mod: sort(EXPRESSION, "MMod", &[("a", EXPRESSION), ("b", EXPRESSION)]),
            m_min: sort(EXPRESSION, "MMin", &[("a", EXPRESSION), ("b", EXPRESSION)]),
            m_max: sort(EXPRESSION, "MMax", &[("a", EXPRESSION), ("b", EXPRESSION)]),
            m_and: sort(EXPRESSION, "MAnd", &[("a", EXPRESSION), ("b", EXPRESSION)]),
            m_or: sort(EXPRESSION, "MOr", &[("a", EXPRESSION), ("b", EXPRESSION)]),
            m_gte: sort(EXPRESSION, "MGte", &[("a", EXPRESSION), ("b", EXPRESSION)]),
            m_lt: sort(EXPRESSION, "MLt", &[("a", EXPRESSION), ("b", EXPRESSION)]),
            m_floorto: sort(
                EXPRESSION,
                "MFloorTo",
                &[("a", EXPRESSION), ("b", EXPRESSION)],
            ),
            m_replace: sort(
                EXPRESSION,
                "MReplace",
                &[("x", EXPRESSION), ("from", EXPRESSION), ("to", EXPRESSION)],
            ),

            e_cons: sort(ELIST, "ECons", &[("head", EXPRESSION), ("tail", ELIST)]),
            e_nil: sort(ELIST, "ENil", &[]),
            m_replace_list: sort(
                ELIST,
                "MReplaceList",
                &[("list", ELIST), ("from", EXPRESSION), ("to", EXPRESSION)],
            ),
            replace_nth_from_end: sort(
                ELIST,
                "ReplaceNthFromEnd",
                &[("list", ELIST), ("to", EXPRESSION), ("ind", I64)],
            ),
            remove_nth_from_end: sort(ELIST, "RemoveNthFromEnd", &[("list", ELIST), ("ind", I64)]),
            row_major: sort(ELIST, "RowMajor", &[("list", ELIST)]),

            f32_dt: sort(DTYPE, "F32", &[]),
            f64_dt: sort(DTYPE, "F64", &[]),
            f16_dt: sort(DTYPE, "F16", &[]),
            bf16_dt: sort(DTYPE, "Bf16", &[]),
            int_dt: sort(DTYPE, "Int", &[]),
            int64_dt: sort(DTYPE, "Int64", &[]),
            uint64_dt: sort(DTYPE, "UInt64", &[]),
            bool_dt: sort(DTYPE, "Bool", &[]),
            f4e2m1_dt: sort(DTYPE, "F4E2M1", &[]),
            f8e4m3fn_dt: sort(DTYPE, "F8E4M3FN", &[]),
            f8e4m3fnuz_dt: sort(DTYPE, "F8E4M3FNUZ", &[]),
            f8e5m2_dt: sort(DTYPE, "F8E5M2", &[]),
            f8e5m2fnuz_dt: sort(DTYPE, "F8E5M2FNUZ", &[]),
            f8ue8m0_dt: sort(DTYPE, "F8UE8M0", &[]),
            i4_dt: sort(DTYPE, "I4", &[]),
            u4_dt: sort(DTYPE, "U4", &[]),
            i8_dt: sort(DTYPE, "I8", &[]),
            u8_dt: sort(DTYPE, "U8", &[]),
            i16_dt: sort(DTYPE, "I16", &[]),
            u16_dt: sort(DTYPE, "U16", &[]),
            tf32_dt: sort(DTYPE, "TF32", &[]),
            f6e2m3_dt: sort(DTYPE, "F6E2M3", &[]),
            f6e3m2_dt: sort(DTYPE, "F6E3M2", &[]),
            p_add: func("+", &["a", "b"]),
            p_sub: func("-", &["a", "b"]),
            p_mul: func("*", &["a", "b"]),
            p_div: func("/", &["a", "b"]),
            p_mod: func("%", &["a", "b"]),
            p_max: func("max", &["a", "b"]),
            p_min: func("min", &["a", "b"]),
            p_and: func("&", &["a", "b"]),
            p_lt: func("<", &["a", "b"]),
            p_gte: func(">=", &["a", "b"]),

            f_len: func("len", &["list"]),
            f_nth: func("nth_from_end", &["list", "index"]),
            f_nelem: func("n_elements", &["list"]),
        }
    }

    /// Register all sort classes and variants into a Program.
    pub fn register(&self, p: &mut Program) {
        p.add_class(EXPRESSION);
        p.add_class(ELIST);
        p.add_class(DTYPE);

        for s in [
            &self.m_num,
            &self.m_iter,
            &self.m_var,
            &self.m_add,
            &self.m_sub,
            &self.m_mul,
            &self.m_ceildiv,
            &self.m_div,
            &self.m_mod,
            &self.m_min,
            &self.m_max,
            &self.m_and,
            &self.m_or,
            &self.m_gte,
            &self.m_lt,
            &self.m_floorto,
            &self.m_replace,
            &self.e_cons,
            &self.e_nil,
            &self.m_replace_list,
            &self.replace_nth_from_end,
            &self.remove_nth_from_end,
            &self.row_major,
            &self.f32_dt,
            &self.f64_dt,
            &self.f16_dt,
            &self.bf16_dt,
            &self.int_dt,
            &self.int64_dt,
            &self.uint64_dt,
            &self.bool_dt,
            &self.f4e2m1_dt,
            &self.f8e4m3fn_dt,
            &self.f8e4m3fnuz_dt,
            &self.f8e5m2_dt,
            &self.f8e5m2fnuz_dt,
            &self.f8ue8m0_dt,
            &self.i4_dt,
            &self.u4_dt,
            &self.i8_dt,
            &self.u8_dt,
            &self.i16_dt,
            &self.u16_dt,
            &self.tf32_dt,
            &self.f6e2m3_dt,
            &self.f6e3m2_dt,
        ] {
            p.add_sort(s);
        }
    }
}

pub fn dtype(e: Term) -> Term {
    app(&func("dtype", &["inp"]), vec![e])
}

pub fn interval_facts_egglog(
    intervals: &shape::DynDimIntervals,
    vars: impl IntoIterator<Item = crate::shape::Symbol>,
) -> String {
    let mut all_vars = FxHashSet::default();
    all_vars.extend(intervals.keys().copied());
    all_vars.extend(vars);

    let mut all_vars = all_vars.into_iter().collect::<Vec<_>>();
    all_vars.sort_unstable(); // Symbol Ord = by name — deterministic fact order

    let mut out = String::new();
    for var in all_vars {
        let interval = intervals
            .get(&var)
            .copied()
            .unwrap_or_else(shape::DimInterval::unbounded);
        let var_expr = mvar(str(&var.to_string()));
        out.push_str(&format!(
            "(set {} {})\n",
            term_to_egglog(&interval_lower(var_expr.clone())),
            interval.min
        ));
        out.push_str(&format!(
            "(set {} {})\n",
            term_to_egglog(&interval_upper(var_expr)),
            interval.max
        ));
        if interval.min == interval.max {
            out.push_str(&format!(
                "(union {} {})\n",
                term_to_egglog(&mvar(str(&var.to_string()))),
                term_to_egglog(&num(i64(interval.min)))
            ));
        }
    }
    out
}

// ---- Normalized Op helpers ----

/// Build an `(Op kind inputs)` IR term.
pub fn op_term(kind: Term, inputs: Term) -> Term {
    Term::App {
        variant: "Op".to_string(),
        args: vec![kind, inputs],
    }
}

/// Build an IList from IR terms: `(ICons t1 (ICons t2 (INil)))`.
pub fn ilist(terms: Vec<Term>) -> Term {
    terms.into_iter().rev().fold(
        Term::App {
            variant: "INil".to_string(),
            args: vec![],
        },
        |tail, head| Term::App {
            variant: "ICons".to_string(),
            args: vec![head, tail],
        },
    )
}

/// Construct a normalized Op call from an OpKind SortDef + named args + input terms.
/// Returns (args, full_op_term) where the op_term is `(Op (XxxKind ...) (ICons ...))`.
pub fn new_op_call(kind_sort: &SortDef, input_names: &[&str]) -> (Args, Term) {
    let (mut args, kind_term) = kind_sort.new_call();
    // Create variables for each input
    let prefix = {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        format!("inp{}", COUNTER.fetch_add(1, Ordering::Relaxed))
    };
    let input_vars: Vec<Term> = input_names
        .iter()
        .map(|name| {
            let var = v(format!("{prefix}_{name}"));
            args.add(name, var.clone());
            var
        })
        .collect();
    let inputs_term = ilist(input_vars);
    args.add("__inputs", inputs_term.clone());
    let op = op_term(kind_term, inputs_term);
    (args, op)
}

pub fn base_expression_egglog() -> String {
    base_expression_egglog_impl(false)
}

pub fn base_expression_egglog_with_intervals() -> String {
    base_expression_egglog_impl(true)
}

/// Generate the egglog program equivalent to `base.egg`.
///
/// This builds the IntExpr, EList, and DType datatypes along with all
/// algebraic rewrites, replacement rules, and list helper functions.
fn base_expression_egglog_impl(use_interval_analysis: bool) -> String {
    let s = BaseSorts::new();

    // Build the program
    let mut p = Program {
        mutual_recursive: true,
        ..Default::default()
    };

    // Rulesets
    p.add_ruleset("expr");
    if use_interval_analysis {
        p.add_ruleset("interval_expr");
        p.add_ruleset("interval_cleanup");
    }
    p.add_ruleset("dtype_prop");
    p.add_ruleset("cleanup");
    p.add_ruleset("post_cleanup");

    // Register all sorts
    s.register(&mut p);
    // Always define interval functions so backend rewrites can use interval
    // facts as optional guards. When interval analysis is disabled these
    // functions simply have no values, so guarded rules do not fire.
    p.add_function(FunctionDef {
        name: "lower".to_string(),
        args: vec![EXPRESSION.name.to_string()],
        ret: I64.name.to_string(),
        merge: Some("(max old new)".to_string()),
    });
    p.add_function(FunctionDef {
        name: "upper".to_string(),
        args: vec![EXPRESSION.name.to_string()],
        ret: I64.name.to_string(),
        merge: Some("(min old new)".to_string()),
    });

    // ---- Algebraic rewrites ----
    // Commutativity
    p.add_rule(rewrite("mul-comm", mul(v("a"), v("b")), mul(v("b"), v("a"))).ruleset("expr"));
    p.add_rule(rewrite("add-comm", add(v("a"), v("b")), add(v("b"), v("a"))).ruleset("expr"));

    // Constant folding: add
    p.add_rule(
        Rule::new()
            .facts(vec![
                peq(v("?e"), add(num(v("a")), num(v("b")))),
                peq(v("?ans"), padd(v("a"), v("b"))),
            ])
            .actions(vec![
                Action::Union(v("?e"), num(v("?ans"))),
                Action::Subsume(add(num(v("a")), num(v("b")))),
            ])
            .ruleset("expr"),
    );

    // Constant folding: sub
    p.add_rule(
        rewrite(
            "sub-const",
            sub(num(v("a")), num(v("b"))),
            num(psub(v("a"), v("b"))),
        )
        .ruleset("expr"),
    );

    // Constant folding: mul
    p.add_rule(
        Rule::new()
            .facts(vec![
                peq(v("?e"), mul(num(v("?a")), num(v("?b")))),
                peq(v("?prod"), pmul(v("?a"), v("?b"))),
            ])
            .actions(vec![
                union(v("?e"), num(v("?prod"))),
                subsume(mul(num(v("?a")), num(v("?b")))),
            ])
            .ruleset("expr"),
    );
    p.add_rule(
        Rule::new()
            .facts(vec![
                peq(v("?expr"), mul(mul(v("?x"), num(v("?a"))), num(v("?b")))),
                peq(v("?prod"), pmul(v("?a"), v("?b"))),
            ])
            .union(v("?expr"), mul(v("?x"), num(v("?prod"))))
            .ruleset("expr")
            .name("fold-right-associated-const-mul"),
    );
    p.add_rule(
        Rule::new()
            .facts(vec![
                peq(v("?expr"), mul(num(v("?b")), mul(v("?x"), num(v("?a"))))),
                peq(v("?prod"), pmul(v("?a"), v("?b"))),
            ])
            .union(v("?expr"), mul(v("?x"), num(v("?prod"))))
            .ruleset("expr")
            .name("fold-left-associated-const-mul"),
    );

    // Constant folding: div (with conditions)
    p.add_rule(
        rewrite(
            "div-const",
            div(num(v("a")), num(v("b"))),
            num(pdiv(v("a"), v("b"))),
        )
        .when(vec![pneq(i64(0), v("b"))])
        .ruleset("expr"),
    );

    // Cancel common factor in division: (a*b)/(a*c) → b/c
    //
    // DISABLED: this rule rewrites to a `div` whose operands are themselves
    // typically `mul`s of stride/shape factors, so the new tree matches the
    // same `div-cancel-factor` pattern again. Combined with `mul-comm` (4
    // orderings of a*b/c*d) it drives a combinatorial blow-up on the deep
    // flat-index expressions produced by stacked unfold-based (flatten_strides is DELETED, P1 2026-08-07; comment kept for rule history)
    // convolutions. At 7 backbone YOLO v11 layers it accounts for ~66k
    // matches in a single early-stage saturate. Productive simplifications
    // (`div-self`, `mod-mul-self`, `div-const`, `merge-dims`) cover the
    // cases we actually need without the explosion.
    // p.add_rule(
    //     rewrite(
    //         "div-cancel-factor",
    //         div(mul(v("a"), v("b")), mul(v("a"), v("c"))),
    //         div(v("b"), v("c")),
    //     )
    //     .ruleset("expr"),
    // );

    // Division self-cancel: a/a → 1
    p.add_rule(rewrite("div-self", div(v("a"), v("a")), num(i64(1))).ruleset("expr"));
    p.add_rule(
        rewrite(
            "div-mul-num-self",
            div(mul(v("?x"), num(v("?n"))), num(v("?n"))),
            v("?x"),
        )
        .when(vec![pgte(v("?n"), i64(1))])
        .ruleset("expr"),
    );
    // `div-mul-num-self` for a symbolic divisor: (x*y)/y → x, so the
    // split of a merged symbolic extent is exact ((H*W)/W → H, which
    // `split_dims` asserts). `mul-comm` puts the divisor on either side of
    // the product. Unconditional, by `div-self`'s convention: a divisor
    // that is a factor of an extent is an extent, and extents are positive.
    // It rewrites to an operand of the matched term, so unlike
    // `div-cancel-factor` it creates nothing for itself to match again.
    p.add_rule(
        rewrite(
            "div-mul-var-self",
            div(mul(v("?x"), v("?y")), v("?y")),
            v("?x"),
        )
        .ruleset("expr"),
    );
    // `div-mul-num-self` for a literal that divides the cofactor:
    // (x*a)/b → x*(a/b) when b divides a (a merged 2-wide pair over a
    // pinned extent, (H*4)/2). It rewrites to a product with a smaller
    // literal and no division, so it cannot feed itself.
    p.add_rule(
        rewrite(
            "div-mul-num-divisor",
            div(mul(v("?x"), num(v("?a"))), num(v("?b"))),
            mul(v("?x"), num(pdiv(v("?a"), v("?b")))),
        )
        .when(vec![
            pgte(v("?b"), i64(1)),
            peq(i64(0), pmod(v("?a"), v("?b"))),
        ])
        .ruleset("expr"),
    );
    // `div-cancel-factor` narrowed to literal cofactors: (x*a)/(x*b) → a/b
    // when b divides a, so a split of a merge over a pinned extent is exact
    // (an upsampled (2*1)*(2W) = W*4 split by 2W). It rewrites to a literal,
    // so it creates nothing for itself to match again.
    p.add_rule(
        rewrite(
            "div-mul-common-factor",
            div(mul(v("?x"), num(v("?a"))), mul(v("?x"), num(v("?b")))),
            num(pdiv(v("?a"), v("?b"))),
        )
        .when(vec![
            pgte(v("?b"), i64(1)),
            peq(i64(0), pmod(v("?a"), v("?b"))),
        ])
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "div-mul-num-plus-rem",
            div(add(mul(v("?x"), num(v("?n"))), num(v("?r"))), num(v("?n"))),
            v("?x"),
        )
        .when(vec![
            pgte(v("?n"), i64(1)),
            pgte(v("?r"), i64(0)),
            plt(v("?r"), v("?n")),
        ])
        .ruleset("expr"),
    );

    // Constant folding: ceildiv
    p.add_rule(
        rewrite(
            "ceildiv-const",
            ceildiv(num(v("a")), num(v("b"))),
            num(pdiv(v("a"), v("b"))),
        )
        .when(vec![
            pneq(i64(0), v("b")),
            peq(i64(0), pmod(v("a"), v("b"))),
        ])
        .ruleset("expr"),
    );

    // Constant folding: max, min, and
    p.add_rule(
        rewrite(
            "max-const",
            max(num(v("a")), num(v("b"))),
            num(pmax(v("a"), v("b"))),
        )
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "min-const",
            min(num(v("a")), num(v("b"))),
            num(pmin(v("a"), v("b"))),
        )
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "and-const",
            and(num(v("a")), num(v("b"))),
            num(pand(v("a"), v("b"))),
        )
        .ruleset("expr"),
    );

    // (The old MFloat(-1.0) <-> MNum(-1) rule pair is DELETED, 2026-08-13:
    // the Rust extractor has no MFloat arm, so the pair only minted
    // unextractable e-nodes into every simplification e-graph.)

    // Identity/zero rules
    p.add_rule(rewrite("add-zero", add(v("a"), num(i64(0))), v("a")).ruleset("expr"));
    p.add_rule(
        Rule::new()
            .fact(peq(v("?e"), mul(v("?a"), num(i64(1)))))
            .union(v("?e"), v("?a"))
            .ruleset("expr"),
    );
    p.add_rule(
        Rule::new()
            .fact(peq(v("?e"), mul(v("?a"), num(i64(0)))))
            .union(v("?e"), num(i64(0)))
            .subsume(mul(v("?a"), num(i64(0))))
            .ruleset("expr"),
    );
    p.add_rule(rewrite("div-one", div(v("a"), num(i64(1))), v("a")).ruleset("expr"));
    p.add_rule(
        rewrite(
            "mod-mul-self",
            modd(mul(v("?x"), v("?y")), v("?y")),
            num(i64(0)),
        )
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "mod-const",
            modd(num(v("a")), num(v("b"))),
            num(pmod(v("a"), v("b"))),
        )
        .when(vec![pneq(i64(0), v("b"))])
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "mod-mul-num-plus-rem",
            modd(add(mul(v("?x"), num(v("?n"))), num(v("?r"))), num(v("?n"))),
            num(v("?r")),
        )
        .when(vec![
            pgte(v("?n"), i64(1)),
            pgte(v("?r"), i64(0)),
            plt(v("?r"), v("?n")),
        ])
        .ruleset("expr"),
    );

    p.add_rule(
        rewrite(
            "mod-mod-larger",
            modd(modd(v("?x"), num(v("?y"))), num(v("?z"))),
            modd(v("?x"), num(v("?y"))),
        )
        .when(vec![
            pgte(v("?z"), v("?y")),
            peq(i64(0), pmod(v("?y"), v("?z"))),
        ])
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "mod-mod-smaller",
            modd(modd(v("?x"), num(v("?y"))), num(v("?z"))),
            modd(v("?x"), num(v("?z"))),
        )
        .when(vec![
            pgte(v("?y"), v("?z")),
            peq(i64(0), pmod(v("?z"), v("?y"))),
        ])
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "merge-dims",
            add(mul(div(v("?z"), v("?x")), v("?x")), modd(v("?z"), v("?x"))),
            v("?z"),
        )
        .ruleset("expr"),
    );

    if use_interval_analysis {
        // ---- Interval analysis and interval-guarded simplifications ----
        p.add_rule(
            Rule::new()
                .fact(peq(v("?e"), num(v("?n"))))
                .set(interval_lower(v("?e")), v("?n"))
                .set(interval_upper(v("?e")), v("?n"))
                .ruleset("interval_expr")
                .name("interval-num-exact"),
        );
        p.add_rule(
            Rule::new()
                .facts(vec![
                    peq(v("?e"), add(v("?a"), v("?b"))),
                    peq(v("?lo_a"), interval_lower(v("?a"))),
                    peq(v("?lo_b"), interval_lower(v("?b"))),
                    peq(v("?sum"), padd(v("?lo_a"), v("?lo_b"))),
                ])
                .set(interval_lower(v("?e")), v("?sum"))
                .when(vec![
                    pgte(v("?lo_a"), i64(0)),
                    pgte(v("?lo_b"), i64(0)),
                    pgte(psub(i64(i64::MAX), v("?lo_b")), v("?lo_a")),
                ])
                .ruleset("interval_expr")
                .name("interval-add-lower-nonnegative"),
        );
        p.add_rule(
            Rule::new()
                .facts(vec![
                    peq(v("?e"), add(v("?a"), v("?b"))),
                    peq(v("?hi_a"), interval_upper(v("?a"))),
                    peq(v("?hi_b"), interval_upper(v("?b"))),
                    peq(v("?sum"), padd(v("?hi_a"), v("?hi_b"))),
                ])
                .set(interval_upper(v("?e")), v("?sum"))
                .when(vec![
                    plt(v("?hi_a"), i64(i64::MAX)),
                    plt(v("?hi_b"), i64(i64::MAX)),
                    pgte(psub(i64(i64::MAX), v("?hi_b")), v("?hi_a")),
                ])
                .ruleset("interval_expr")
                .name("interval-add-upper-finite"),
        );
        p.add_rule(
            Rule::new()
                .facts(vec![
                    peq(v("?e"), min(v("?a"), v("?b"))),
                    peq(v("?lo_a"), interval_lower(v("?a"))),
                    peq(v("?lo_b"), interval_lower(v("?b"))),
                ])
                .set(interval_lower(v("?e")), pmin(v("?lo_a"), v("?lo_b")))
                .ruleset("interval_expr")
                .name("interval-min-lower"),
        );
        p.add_rule(
            Rule::new()
                .facts(vec![
                    peq(v("?e"), min(v("?a"), v("?b"))),
                    peq(v("?hi_a"), interval_upper(v("?a"))),
                    peq(v("?hi_b"), interval_upper(v("?b"))),
                ])
                .set(interval_upper(v("?e")), pmin(v("?hi_a"), v("?hi_b")))
                .ruleset("interval_expr")
                .name("interval-min-upper"),
        );
        p.add_rule(
            Rule::new()
                .facts(vec![
                    peq(v("?e"), max(v("?a"), v("?b"))),
                    peq(v("?lo_a"), interval_lower(v("?a"))),
                    peq(v("?lo_b"), interval_lower(v("?b"))),
                ])
                .set(interval_lower(v("?e")), pmax(v("?lo_a"), v("?lo_b")))
                .ruleset("interval_expr")
                .name("interval-max-lower"),
        );
        p.add_rule(
            Rule::new()
                .facts(vec![
                    peq(v("?e"), max(v("?a"), v("?b"))),
                    peq(v("?hi_a"), interval_upper(v("?a"))),
                    peq(v("?hi_b"), interval_upper(v("?b"))),
                ])
                .set(interval_upper(v("?e")), pmax(v("?hi_a"), v("?hi_b")))
                .ruleset("interval_expr")
                .name("interval-max-upper"),
        );
        p.add_rule(
            rewrite("interval-lt-true", lt(v("?x"), num(v("?n"))), num(i64(1)))
                .when(vec![
                    peq(v("?hi"), interval_upper(v("?x"))),
                    plt(v("?hi"), v("?n")),
                ])
                .ruleset("interval_expr"),
        );
        p.add_rule(
            rewrite("interval-lt-false", lt(v("?x"), num(v("?n"))), num(i64(0)))
                .when(vec![
                    peq(v("?lo"), interval_lower(v("?x"))),
                    pgte(v("?lo"), v("?n")),
                ])
                .ruleset("interval_expr"),
        );
        p.add_rule(
            rewrite("interval-gte-true", gte(v("?x"), num(v("?n"))), num(i64(1)))
                .when(vec![
                    peq(v("?lo"), interval_lower(v("?x"))),
                    pgte(v("?lo"), v("?n")),
                ])
                .ruleset("interval_expr"),
        );
        p.add_rule(
            rewrite(
                "interval-gte-false",
                gte(v("?x"), num(v("?n"))),
                num(i64(0)),
            )
            .when(vec![
                peq(v("?hi"), interval_upper(v("?x"))),
                plt(v("?hi"), v("?n")),
            ])
            .ruleset("interval_expr"),
        );
        p.add_rule(
            rewrite(
                "interval-min-right-identity",
                min(v("?x"), num(v("?n"))),
                v("?x"),
            )
            .when(vec![
                peq(v("?hi"), interval_upper(v("?x"))),
                pgte(v("?n"), v("?hi")),
            ])
            .ruleset("interval_expr"),
        );
        p.add_rule(
            rewrite(
                "interval-max-right-identity",
                max(v("?x"), num(v("?n"))),
                v("?x"),
            )
            .when(vec![
                peq(v("?lo"), interval_lower(v("?x"))),
                pgte(v("?lo"), v("?n")),
            ])
            .ruleset("interval_expr"),
        );
        p.add_rule(
            rewrite("interval-mod-small", modd(v("?x"), num(v("?n"))), v("?x"))
                .when(vec![
                    pgte(v("?n"), i64(1)),
                    peq(v("?lo"), interval_lower(v("?x"))),
                    peq(v("?hi"), interval_upper(v("?x"))),
                    pgte(v("?lo"), i64(0)),
                    plt(v("?hi"), v("?n")),
                ])
                .ruleset("interval_expr"),
        );
        p.add_rule(
            rewrite(
                "interval-div-small",
                div(v("?x"), num(v("?n"))),
                num(i64(0)),
            )
            .when(vec![
                pgte(v("?n"), i64(1)),
                peq(v("?lo"), interval_lower(v("?x"))),
                peq(v("?hi"), interval_upper(v("?x"))),
                pgte(v("?lo"), i64(0)),
                plt(v("?hi"), v("?n")),
            ])
            .ruleset("interval_expr"),
        );

        // Bounds of a remainder and of a quotient by a positive literal, and
        // the min/max collapse they enable. These are the literal-divisor
        // cases of the tensor e-graph's "bounds of IntTruncRem", "bounds of
        // IntTruncDiv" and "IntMin/IntMax collapses when bounds decide the
        // winner" rules (egglog_preamble.egg). Every one of them only sets a
        // bound on a term that already exists or unions a term with one of
        // its own operands, so none of them creates a term.
        //
        // `x % n` never exceeds `n - 1`, whatever the sign of `x`: the
        // remainder of a negative dividend is not positive.
        p.add_rule(
            Rule::new()
                .fact(peq(v("?e"), modd(v("?x"), num(v("?n")))))
                .when(vec![pgte(v("?n"), i64(1))])
                .set(interval_upper(v("?e")), psub(v("?n"), i64(1)))
                .ruleset("interval_expr")
                .name("interval-mod-upper"),
        );
        // It is at least 0 only for a non-negative dividend (`-1 % 8` is -1).
        p.add_rule(
            Rule::new()
                .facts(vec![
                    peq(v("?e"), modd(v("?x"), num(v("?n")))),
                    peq(v("?lo"), interval_lower(v("?x"))),
                ])
                .when(vec![pgte(v("?n"), i64(1)), pgte(v("?lo"), i64(0))])
                .set(interval_lower(v("?e")), i64(0))
                .ruleset("interval_expr")
                .name("interval-mod-lower-nonnegative"),
        );
        // `x / n` is monotone in `x`. The non-negative dividend keeps the
        // bounds true whether the division truncates or floors.
        p.add_rule(
            Rule::new()
                .facts(vec![
                    peq(v("?e"), div(v("?x"), num(v("?n")))),
                    peq(v("?lo"), interval_lower(v("?x"))),
                ])
                .when(vec![pgte(v("?n"), i64(1)), pgte(v("?lo"), i64(0))])
                .set(interval_lower(v("?e")), pdiv(v("?lo"), v("?n")))
                .ruleset("interval_expr")
                .name("interval-div-lower-nonnegative"),
        );
        p.add_rule(
            Rule::new()
                .facts(vec![
                    peq(v("?e"), div(v("?x"), num(v("?n")))),
                    peq(v("?lo"), interval_lower(v("?x"))),
                    peq(v("?hi"), interval_upper(v("?x"))),
                ])
                .when(vec![pgte(v("?n"), i64(1)), pgte(v("?lo"), i64(0))])
                .set(interval_upper(v("?e")), pdiv(v("?hi"), v("?n")))
                .ruleset("interval_expr")
                .name("interval-div-upper-nonnegative"),
        );
        // A min or max whose operand ranges do not overlap is the operand
        // the ranges pick. `interval-min-right-identity` and
        // `interval-max-right-identity` above are the literal-operand cases;
        // they stay because they fire a round before the literal's own
        // bounds exist.
        p.add_rule(
            rewrite("interval-min-picks-left", min(v("?a"), v("?b")), v("?a"))
                .when(vec![
                    peq(v("?hi"), interval_upper(v("?a"))),
                    peq(v("?lo"), interval_lower(v("?b"))),
                    pgte(v("?lo"), v("?hi")),
                ])
                .ruleset("interval_expr"),
        );
        p.add_rule(
            rewrite("interval-min-picks-right", min(v("?a"), v("?b")), v("?b"))
                .when(vec![
                    peq(v("?hi"), interval_upper(v("?b"))),
                    peq(v("?lo"), interval_lower(v("?a"))),
                    pgte(v("?lo"), v("?hi")),
                ])
                .ruleset("interval_expr"),
        );
        p.add_rule(
            rewrite("interval-max-picks-left", max(v("?a"), v("?b")), v("?a"))
                .when(vec![
                    peq(v("?lo"), interval_lower(v("?a"))),
                    peq(v("?hi"), interval_upper(v("?b"))),
                    pgte(v("?lo"), v("?hi")),
                ])
                .ruleset("interval_expr"),
        );
        p.add_rule(
            rewrite("interval-max-picks-right", max(v("?a"), v("?b")), v("?b"))
                .when(vec![
                    peq(v("?lo"), interval_lower(v("?b"))),
                    peq(v("?hi"), interval_upper(v("?a"))),
                    pgte(v("?lo"), v("?hi")),
                ])
                .ruleset("interval_expr"),
        );

        // The bounds are analysis results, not terms. A serialized e-graph
        // shows each one as a node in the class of its value, with the
        // bounded expression as its child: for `s` in [0, 127] the literal
        // 127 appears to be spellable as "the upper bound of s", which ties
        // every literal back to the expressions it bounds. Delete them once
        // the rewrites are done so that extraction only sees terms.
        for bound in [interval_lower, interval_upper] {
            p.add_rule(
                Rule::new()
                    .fact(peq(v("?bound"), bound(v("?e"))))
                    .action(Action::Delete(bound(v("?e"))))
                    .ruleset("interval_cleanup"),
            );
        }
    }

    // `div-div`, restricted to nested constant divisors only. The original
    // unconstrained form `(a/b)/c → a/(b*c)` produces a new `div` whose
    // denominator matches the same rule again as soon as `a` is itself a
    // `div`, and the old flatten_strides (DELETED, P1 2026-08-07) produced 4-deep div chains for every
    // conv. Under `(saturate expr)` the unrestricted version is the single
    // biggest match generator on YOLO v11 (~200k matches at 7 layers,
    // growing super-linearly). Restricting both divisors to numeric
    // literals keeps the productive constant-folding case
    // (e.g. `((w+7)/2)/2 → (w+7)/4`) while completely avoiding the
    // explosion on stride/index expressions whose denominators are
    // composite expressions like `c_in*H*W`.
    p.add_rule(
        rewrite(
            "div-div-num",
            div(div(v("a"), num(v("?b"))), num(v("?c"))),
            div(v("a"), num(pmul(v("?b"), v("?c")))),
        )
        .when(vec![
            pgte(v("?b"), i64(1)),
            pgte(v("?c"), i64(1)),
            plt(v("?b"), i64(3_037_000_500)),
            plt(v("?c"), i64(3_037_000_500)),
        ])
        .ruleset("expr"),
    );

    p.add_rule(
        rewrite(
            "add-div",
            add(div(v("a"), v("b")), v("c")),
            div(add(v("a"), mul(v("c"), v("b"))), v("b")),
        )
        .ruleset("expr"),
    );
    p.add_rule(rewrite("add-sub-cancel", add(v("a"), sub(v("b"), v("a"))), v("b")).ruleset("expr"));
    p.add_rule(
        rewrite("add-sub-cancel2", add(sub(v("b"), v("a")), v("a")), v("b")).ruleset("expr"),
    );
    p.add_rule(rewrite("sub-self", sub(v("a"), v("a")), num(i64(0))).ruleset("expr"));
    p.add_rule(
        rewrite(
            "add-sub-const",
            add(sub(v("a"), num(v("?b"))), num(v("?c"))),
            sub(v("a"), num(psub(v("?b"), v("?c")))),
        )
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "add-sub-const2",
            add(num(v("?c")), sub(v("a"), num(v("?b")))),
            sub(v("a"), num(psub(v("?b"), v("?c")))),
        )
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "sub-add-const",
            sub(add(v("a"), num(v("?b"))), num(v("?c"))),
            add(v("a"), num(psub(v("?b"), v("?c")))),
        )
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "sub-sub-const",
            sub(sub(v("a"), num(v("?b"))), num(v("?c"))),
            sub(v("a"), num(padd(v("?b"), v("?c")))),
        )
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "factor",
            add(mul(v("a"), v("b")), mul(v("a"), v("c"))),
            mul(v("a"), add(v("b"), v("c"))),
        )
        .ruleset("expr"),
    );
    p.add_rule(rewrite("double", add(v("a"), v("a")), mul(num(i64(2)), v("a"))).ruleset("expr"));

    // Constant folding through associativity
    p.add_rule(
        Rule::new()
            .facts(vec![
                peq(v("?e"), add(add(v("?a"), num(v("?b"))), num(v("?c")))),
                peq(v("?ans"), padd(v("?b"), v("?c"))),
            ])
            .union(v("?e"), add(v("?a"), num(v("?ans"))))
            .subsume(add(add(v("?a"), num(v("?b"))), num(v("?c"))))
            .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "add-assoc-var",
            add(add(num(v("?b")), mvar(v("?v"))), num(v("?c"))),
            add(mvar(v("?v")), num(padd(v("?b"), v("?c")))),
        )
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "add-assoc-mul",
            add(add(num(v("?b")), mul(v("?n"), v("?a"))), num(v("?c"))),
            add(mul(v("?n"), v("?a")), num(padd(v("?b"), v("?c")))),
        )
        .ruleset("expr"),
    );

    // Combine like terms: (n*a) + a -> (n+1)*a
    p.add_rule(
        rewrite(
            "combine-like-1",
            add(mul(num(v("?n")), v("?a")), v("?a")),
            mul(num(padd(v("?n"), i64(1))), v("?a")),
        )
        .subsume(add(mul(num(v("?n")), v("?a")), v("?a")))
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "combine-like-2",
            add(v("?a"), mul(num(v("?n")), v("?a"))),
            mul(num(padd(v("?n"), i64(1))), v("?a")),
        )
        .subsume(add(v("?a"), mul(num(v("?n")), v("?a"))))
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "combine-like-3",
            add(mul(v("?a"), num(v("?n"))), v("?a")),
            mul(num(padd(v("?n"), i64(1))), v("?a")),
        )
        .subsume(add(mul(v("?a"), num(v("?n"))), v("?a")))
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "combine-like-4",
            add(v("?a"), mul(v("?a"), num(v("?n")))),
            mul(num(padd(v("?n"), i64(1))), v("?a")),
        )
        .subsume(add(v("?a"), mul(v("?a"), num(v("?n")))))
        .ruleset("expr"),
    );

    // Combine repeated variables: ((a + v) + v) -> (a + 2*v)
    p.add_rule(
        rewrite(
            "combine-var-1",
            add(add(v("?a"), mvar(v("?v"))), mvar(v("?v"))),
            add(v("?a"), mul(num(i64(2)), mvar(v("?v")))),
        )
        .subsume(add(add(v("?a"), mvar(v("?v"))), mvar(v("?v"))))
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "combine-var-2",
            add(add(mvar(v("?v")), v("?a")), mvar(v("?v"))),
            add(v("?a"), mul(num(i64(2)), mvar(v("?v")))),
        )
        .subsume(add(add(mvar(v("?v")), v("?a")), mvar(v("?v"))))
        .ruleset("expr"),
    );

    // Accumulate: ((n*a + b) + a) -> ((n+1)*a + b)
    p.add_rule(
        rewrite(
            "accum-1",
            add(add(mul(num(v("?n")), v("?a")), v("?b")), v("?a")),
            add(mul(num(padd(v("?n"), i64(1))), v("?a")), v("?b")),
        )
        .subsume(add(add(mul(num(v("?n")), v("?a")), v("?b")), v("?a")))
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "accum-2",
            add(add(v("?b"), mul(num(v("?n")), v("?a"))), v("?a")),
            add(v("?b"), mul(num(padd(v("?n"), i64(1))), v("?a"))),
        )
        .subsume(add(add(v("?b"), mul(num(v("?n")), v("?a"))), v("?a")))
        .ruleset("expr"),
    );

    // ---- Replacement over expressions ----
    p.add_rule(
        rewrite("replace-match", replace(v("?x"), v("?y"), v("?z")), v("?z"))
            .when(vec![peq(v("?x"), v("?y"))])
            .ruleset("expr"),
    );

    // Replacement distributes over binary ops
    #[allow(clippy::type_complexity)]
    let binary_ops: Vec<(&str, Box<dyn Fn(Term, Term) -> Term>)> = vec![
        ("MAdd", Box::new(&add)),
        ("MSub", Box::new(&sub)),
        ("MMul", Box::new(&mul)),
        ("MDiv", Box::new(&div)),
        ("MCeilDiv", Box::new(&ceildiv)),
        ("MMod", Box::new(&modd)),
        ("MMin", Box::new(&min)),
        ("MMax", Box::new(&max)),
        ("MFloorTo", Box::new(&floorto)),
    ];
    for (name, op) in &binary_ops {
        p.add_rule(
            rewrite(
                &format!("replace-{}", name),
                replace(op(v("?a"), v("?b")), v("?x"), v("?y")),
                op(
                    replace(v("?a"), v("?x"), v("?y")),
                    replace(v("?b"), v("?x"), v("?y")),
                ),
            )
            .ruleset("expr"),
        );
    }

    p.add_rule(
        rewrite(
            "replace-num",
            replace(num(v("?n")), v("?x"), v("?y")),
            num(v("?n")),
        )
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "replace-var-miss",
            replace(mvar(v("?z")), v("?find"), v("?replace")),
            mvar(v("?z")),
        )
        .when(vec![pneq(v("?find"), mvar(v("?z")))])
        .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "replace-iter-miss",
            replace(iter(), v("?find"), v("?replace")),
            iter(),
        )
        .when(vec![pneq(v("?find"), iter())])
        .ruleset("expr"),
    );

    // ---- EList helper functions ----
    p.add_function(FunctionDef {
        name: "len".into(),
        args: vec!["EList".into()],
        ret: "i64".into(),
        merge: Some("new".into()),
    });
    p.add_rule(
        Rule::new()
            .fact(peq(v("?e"), nil()))
            .action(Action::Set(len_f(v("?e")), i64(0)))
            .ruleset("expr"),
    );
    p.add_rule(
        Rule::new()
            .facts(vec![
                peq(v("?e"), cons(v("?expr"), v("?list"))),
                peq(v("?prev_len"), len_f(v("?list"))),
            ])
            .action(Action::Set(len_f(v("?e")), padd(v("?prev_len"), i64(1))))
            .ruleset("expr"),
    );

    p.add_function(FunctionDef {
        name: "nth_from_end".into(),
        args: vec!["EList".into(), "i64".into()],
        ret: "IntExpr".into(),
        merge: Some("new".into()),
    });
    p.add_rule(
        Rule::new()
            .facts(vec![
                peq(v("?e"), cons(v("?expr"), v("?list"))),
                peq(v("?list_len"), len_f(v("?list"))),
            ])
            .action(Action::Set(nth_f(v("?e"), v("?list_len")), v("?expr")))
            .ruleset("expr"),
    );
    p.add_rule(
        Rule::new()
            .facts(vec![
                peq(v("?e"), cons(v("?expr"), v("?list"))),
                peq(v("?other_nth"), nth_f(v("?list"), v("?n"))),
            ])
            .action(Action::Set(nth_f(v("?e"), v("?n")), v("?other_nth")))
            .ruleset("expr"),
    );

    p.add_function(FunctionDef {
        name: "n_elements".into(),
        args: vec!["EList".into()],
        ret: "IntExpr".into(),
        merge: Some("new".into()),
    });
    p.add_rule(
        Rule::new()
            .fact(peq(v("?e"), nil()))
            .action(Action::Set(nelem_f(v("?e")), num(i64(1))))
            .ruleset("expr"),
    );
    p.add_rule(
        Rule::new()
            .facts(vec![
                peq(v("?e"), cons(v("?dim"), v("?other"))),
                peq(v("?other_elems"), nelem_f(v("?other"))),
            ])
            .action(Action::Set(
                nelem_f(v("?e")),
                mul(v("?dim"), v("?other_elems")),
            ))
            .ruleset("expr"),
    );

    // RowMajor rules (z-strides: base stride is MIter/'z', not 1)
    p.add_rule(
        Rule::new()
            .facts(vec![
                peq(v("?other"), cons(v("?other_dim"), v("?other_other"))),
                peq(v("?list"), cons(v("?d"), v("?other"))),
                peq(v("?e"), rowmajor(v("?list"))),
                peq(v("?n_elems"), nelem_f(v("?other"))),
            ])
            .action(Action::Union(
                v("?e"),
                cons(mul(v("?n_elems"), iter()), rowmajor(v("?other"))),
            ))
            .ruleset("expr"),
    );
    p.add_rule(
        rewrite(
            "rowmajor-base",
            rowmajor(cons(v("?dim"), nil())),
            cons(iter(), nil()),
        )
        .ruleset("expr"),
    );

    // MReplaceList / ReplaceNthFromEnd / RemoveNthFromEnd
    p.add_rule(
        rewrite(
            "replace-list-cons",
            replace_list(cons(v("?expr"), v("?list")), v("?from"), v("?to")),
            cons(
                replace(v("?expr"), v("?from"), v("?to")),
                replace_list(v("?list"), v("?from"), v("?to")),
            ),
        )
        .ruleset("expr"),
    );

    // ReplaceNthFromEnd: match case (ind == len list)
    p.add_rule(
        Rule::new()
            .facts(vec![
                peq(
                    v("?e"),
                    replace_nth(cons(v("?expr"), v("?list")), v("?to"), v("?ind")),
                ),
                peq(v("?ind"), len_f(v("?list"))),
            ])
            .action(Action::Union(v("?e"), cons(v("?to"), v("?list"))))
            .ruleset("expr"),
    );
    // ReplaceNthFromEnd: recurse case (ind < len list)
    p.add_rule(
        Rule::new()
            .facts(vec![
                peq(
                    v("?e"),
                    replace_nth(cons(v("?expr"), v("?list")), v("?to"), v("?ind")),
                ),
                plt(v("?ind"), len_f(v("?list"))),
            ])
            .action(Action::Union(
                v("?e"),
                cons(v("?expr"), replace_nth(v("?list"), v("?to"), v("?ind"))),
            ))
            .ruleset("expr"),
    );

    // RemoveNthFromEnd: match case (ind == len list)
    p.add_rule(
        Rule::new()
            .facts(vec![
                peq(v("?e"), remove_nth(cons(v("?expr"), v("?list")), v("?ind"))),
                peq(v("?ind"), len_f(v("?list"))),
            ])
            .action(Action::Union(v("?e"), v("?list")))
            .ruleset("expr"),
    );
    // RemoveNthFromEnd: recurse case (ind < len list)
    p.add_rule(
        Rule::new()
            .facts(vec![
                peq(v("?e"), remove_nth(cons(v("?expr"), v("?list")), v("?ind"))),
                plt(v("?ind"), len_f(v("?list"))),
            ])
            .action(Action::Union(
                v("?e"),
                cons(v("?expr"), remove_nth(v("?list"), v("?ind"))),
            ))
            .ruleset("expr"),
    );

    p.to_egglog_string()
}

/// Generate the cleanup rules that delete intermediate helper nodes
/// (MReplace, MReplaceList, ReplaceNthFromEnd, RemoveNthFromEnd, RowMajor,
/// and the helper functions len, nth_from_end, n_elements).
pub fn base_cleanup_egglog() -> String {
    let mut p = Program::default();
    p.add_ruleset("base_cleanup");

    // Delete sort-based intermediates
    #[allow(clippy::type_complexity)]
    let sort_cleanups: &[(&str, &dyn Fn(Vec<Term>) -> Term, &[&str])] = &[
        (
            "MReplace",
            &|a| replace(a[0].clone(), a[1].clone(), a[2].clone()),
            &["a", "b", "c"],
        ),
        (
            "MReplaceList",
            &|a| replace_list(a[0].clone(), a[1].clone(), a[2].clone()),
            &["a", "b", "c"],
        ),
        (
            "ReplaceNthFromEnd",
            &|a| replace_nth(a[0].clone(), a[1].clone(), a[2].clone()),
            &["a", "b", "c"],
        ),
        (
            "RemoveNthFromEnd",
            &|a| remove_nth(a[0].clone(), a[1].clone()),
            &["a", "b"],
        ),
        ("RowMajor", &|a| rowmajor(a[0].clone()), &["x"]),
    ];
    for (name, ctor, vars) in sort_cleanups {
        let args: Vec<Term> = vars.iter().map(v).collect();
        let term = ctor(args);
        p.add_rule(
            Rule::new()
                .fact(peq(v("?m"), term.clone()))
                .action(Action::Delete(term))
                .ruleset("base_cleanup"),
        );
        let _ = name; // used only for clarity
    }

    // Delete function-based intermediates
    #[allow(clippy::type_complexity)]
    let fn_cleanups: &[(&str, fn(Vec<Term>) -> Term, usize)] = &[
        ("len", |a| len_f(a[0].clone()), 1),
        ("nth_from_end", |a| nth_f(a[0].clone(), a[1].clone()), 2),
        ("n_elements", |a| nelem_f(a[0].clone()), 1),
    ];
    for (_name, ctor, arity) in fn_cleanups {
        let var_names: Vec<&str> = match arity {
            1 => vec!["?x"],
            2 => vec!["?x", "?y"],
            _ => unreachable!(),
        };
        let args: Vec<Term> = var_names.iter().map(v).collect();
        let term = ctor(args);
        p.add_rule(
            Rule::new()
                .fact(peq(v("?m"), term.clone()))
                .action(Action::Delete(term))
                .ruleset("base_cleanup"),
        );
    }

    p.to_egglog_string()
}
