import pytest

from pishield.categorical_requirements.signed_clauses import (
    ParseError,
    SignedClause,
    SignedLiteral,
    clause_satisfied,
    constraints_satisfied,
    parse_constraints,
)


# --------------------------------------------------------------------------
# SignedLiteral / SignedClause
# --------------------------------------------------------------------------

def test_literal_repr_sorts_values():
    assert repr(SignedLiteral(3, frozenset({2, 0, 1}))) == '[0,1,2]:y_3'


def test_clause_repr():
    clause = SignedClause((
        SignedLiteral(0, frozenset({1})),
        SignedLiteral(1, frozenset({0, 2})),
    ))
    assert repr(clause) == '[1]:y_0 or [0,2]:y_1'


def test_empty_clause_repr_is_false():
    assert repr(SignedClause(())) == 'FALSE'


def test_from_literals_merges_duplicate_variables():
    # Two literals over the same variable collapse to their union, S1 u S2.
    clause = SignedClause.from_literals([
        SignedLiteral(0, frozenset({1})),
        SignedLiteral(0, frozenset({2})),
    ])
    assert len(clause.literals) == 1
    assert clause.get(0) == frozenset({1, 2})


def test_from_literals_sorts_by_variable():
    clause = SignedClause.from_literals([
        SignedLiteral(2, frozenset({0})),
        SignedLiteral(0, frozenset({1})),
    ])
    assert [lit.var for lit in clause.literals] == [0, 2]


def test_variables_get_and_drop():
    clause = SignedClause.from_literals([
        SignedLiteral(0, frozenset({1})),
        SignedLiteral(1, frozenset({0})),
    ])
    assert clause.variables == frozenset({0, 1})
    assert clause.get(0) == frozenset({1})
    assert clause.get(7) is None
    assert clause.drop(0).variables == frozenset({1})
    assert clause.drop(7) == clause


def test_variables_is_cached_but_equality_ignores_it():
    # `variables` is a cached_property on a frozen dataclass; touching it must
    # not disturb equality or hashing, which key off `literals` alone.
    a = SignedClause.from_literals([SignedLiteral(0, frozenset({1}))])
    b = SignedClause.from_literals([SignedLiteral(0, frozenset({1}))])
    _ = a.variables
    assert a == b
    assert hash(a) == hash(b)
    assert len({a, b}) == 1


def test_clause_satisfied():
    clause = SignedClause.from_literals([
        SignedLiteral(0, frozenset({1, 2})),
        SignedLiteral(1, frozenset({0})),
    ])
    assert clause_satisfied(clause, {0: 1})
    assert clause_satisfied(clause, {1: 0})
    assert not clause_satisfied(clause, {0: 0, 1: 1})
    # A variable absent from the assignment cannot satisfy the clause.
    assert not clause_satisfied(clause, {})


def test_constraints_satisfied_requires_every_clause():
    c1 = SignedClause.from_literals([SignedLiteral(0, frozenset({0}))])
    c2 = SignedClause.from_literals([SignedLiteral(1, frozenset({0}))])
    assert constraints_satisfied([c1, c2], {0: 0, 1: 0})
    assert not constraints_satisfied([c1, c2], {0: 0, 1: 1})
    assert constraints_satisfied([], {})


# --------------------------------------------------------------------------
# Parser: directives
# --------------------------------------------------------------------------

def test_parse_minimal():
    cs = parse_constraints('var a 2\nvar b 3\n[0]:a or [1,2]:b\n')
    assert cs.var_names == ['a', 'b']
    assert cs.var_domains == [2, 3]
    assert len(cs.clauses) == 1
    assert cs.clauses[0].get(0) == frozenset({0})
    assert cs.clauses[0].get(1) == frozenset({1, 2})


def test_ordering_defaults_to_declaration_order():
    cs = parse_constraints('var a 2\nvar b 2\nvar c 2\n')
    assert cs.ordering == [0, 1, 2]


def test_explicit_ordering():
    cs = parse_constraints('var a 2\nvar b 2\nvar c 2\nordering c a b\n')
    assert cs.ordering == [2, 0, 1]


def test_ordering_accepts_comma_separator():
    cs = parse_constraints('var a 2\nvar b 2\nordering b, a\n')
    assert cs.ordering == [1, 0]


def test_blank_lines_ignored():
    cs = parse_constraints('\n\nvar a 2\n\n\n[0]:a\n\n')
    assert cs.var_names == ['a']
    assert len(cs.clauses) == 1


def test_whitespace_inside_literal_tolerated():
    cs = parse_constraints('var a 3\n[ 0 , 2 ] : a\n')
    assert cs.clauses[0].get(0) == frozenset({0, 2})


def test_empty_value_set_is_allowed():
    # `[]:a` is an unsatisfiable literal, not a parse error -- the compiler is
    # what decides the constraint set is unsatisfiable.
    cs = parse_constraints('var a 2\n[]:a\n')
    assert cs.clauses[0].get(0) == frozenset()


def test_value_base_shifts_values():
    cs = parse_constraints('var a 3\nvalue-base 1\n[1,3]:a\n')
    assert cs.value_base == 1
    # 1 and 3 are stored internally as 0 and 2.
    assert cs.clauses[0].get(0) == frozenset({0, 2})


def test_value_base_shifts_the_valid_range():
    # With value-base 1 and domain 3 the valid values are 1..3; 0 is now out.
    with pytest.raises(ParseError, match='out of range'):
        parse_constraints('var a 3\nvalue-base 1\n[0]:a\n')


# --------------------------------------------------------------------------
# Parser: comments are not supported
# --------------------------------------------------------------------------

def test_full_line_comment_rejected():
    with pytest.raises(ParseError, match='comments are not supported'):
        parse_constraints('# a note\nvar a 2\n[0]:a\n')


def test_trailing_comment_rejected():
    with pytest.raises(ParseError, match='comments are not supported'):
        parse_constraints('var a 2\n[0]:a  # a note\n')


def test_comment_error_reports_line_number():
    with pytest.raises(ParseError, match='line 3'):
        parse_constraints('var a 2\nvar b 2\n# a note\n[0]:a\n')


# --------------------------------------------------------------------------
# Parser: errors
# --------------------------------------------------------------------------

def test_no_variables_declared():
    with pytest.raises(ParseError, match='no variables declared'):
        parse_constraints('\n\n')


def test_variable_redeclared():
    with pytest.raises(ParseError, match='redeclared'):
        parse_constraints('var a 2\nvar a 3\n')


def test_non_positive_domain():
    with pytest.raises(ParseError, match='must be positive'):
        parse_constraints('var a 0\n')


def test_reserved_variable_name():
    with pytest.raises(ParseError, match='reserved keyword'):
        parse_constraints('var or 2\n')


def test_unknown_variable_in_clause():
    with pytest.raises(ParseError, match="unknown variable 'b'"):
        parse_constraints('var a 2\n[0]:b\n')


def test_unknown_variable_in_ordering():
    with pytest.raises(ParseError, match="unknown variable 'b'"):
        parse_constraints('var a 2\nordering a b\n')


def test_ordering_declared_twice():
    with pytest.raises(ParseError, match='ordering already declared'):
        parse_constraints('var a 2\nvar b 2\nordering a b\nordering b a\n')


def test_ordering_must_be_a_permutation():
    with pytest.raises(ParseError, match='permutation'):
        parse_constraints('var a 2\nvar b 2\nordering a\n')


def test_ordering_rejects_repeated_variable():
    with pytest.raises(ParseError, match='permutation'):
        parse_constraints('var a 2\nvar b 2\nordering a a\n')


def test_value_base_declared_twice():
    with pytest.raises(ParseError, match='already declared'):
        parse_constraints('var a 2\nvalue-base 1\nvalue-base 2\n')


def test_value_base_after_clauses():
    with pytest.raises(ParseError, match='before any clauses'):
        parse_constraints('var a 2\n[0]:a\nvalue-base 1\n')


def test_value_out_of_range():
    with pytest.raises(ParseError, match='out of range'):
        parse_constraints('var a 2\n[5]:a\n')


def test_malformed_literal():
    with pytest.raises(ParseError, match='malformed literal'):
        parse_constraints('var a 2\na = 0\n')


def test_legacy_clause_keyword():
    with pytest.raises(ParseError, match='`clause` keyword is no longer used'):
        parse_constraints('var a 2\nclause [0]:a\n')


def test_legacy_order_keyword():
    with pytest.raises(ParseError, match='renamed to'):
        parse_constraints('var a 2\nvar b 2\norder a b\n')


def test_legacy_pipe_separator():
    with pytest.raises(ParseError, match='`\\|` is no longer used'):
        parse_constraints('var a 2\nvar b 2\n[0]:a | [0]:b\n')
