from pathlib import Path
import sys

import pytest
import sympy as sp
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.schemas.common import ExpressionContextData, FunctionDefData, SignalData, TIME_SYMBOL


def test_signal_scalar_number_roundtrips_and_evaluates():
    signal = SignalData.model_validate(0.5)
    context = ExpressionContextData()

    assert signal.model_dump(mode="json") == 0.5
    assert signal.to_sympy(context) == sp.Float(0.5)
    assert signal.evaluate(context, t=2.0) == pytest.approx(0.5)


def test_signal_expression_realizes_to_sympy_expr():
    signal = SignalData.model_validate("0.35 + brightness_slope*t")
    context = ExpressionContextData(constants={"brightness_slope": 0.225})

    expr = signal.to_sympy(context)
    expected = sp.Float(0.35) + sp.Float(0.225) * TIME_SYMBOL

    assert isinstance(expr, sp.Expr)
    assert sp.simplify(expr - expected) == 0


def test_signal_piecewise_roundtrips_and_validates_ordering():
    signal = SignalData.model_validate([[0.0, 0.1], [0.5, "t"]])

    assert signal.is_piecewise
    assert signal.model_dump(mode="json") == [[0.0, 0.1], [0.5, "t"]]

    with pytest.raises(ValidationError):
        SignalData.model_validate([[0.5, "t"], [0.0, 0.1]])


def test_signal_realization_resolves_functions_and_signals():
    context = ExpressionContextData(
        constants={"base_tension": 0.62},
        variables={"vibrato_hz": 5.0},
        functions={"osc": FunctionDefData(args=["t", "freq"], expr="sin(2*pi*freq*t)")},
        signals={"wobble": SignalData.model_validate("0.04*osc(t, vibrato_hz)")},
    )
    signal = SignalData.model_validate("base_tension + wobble")

    expr = signal.to_sympy(context)

    assert isinstance(expr, sp.Expr)
    assert signal.evaluate(context, t=0.0) == pytest.approx(0.62)


def test_signal_realization_subsegments_piecewise_dependencies():
    context = ExpressionContextData(
        signals={
            "envelope": SignalData.model_validate([[0.0, 1.0], [1.0, 2.0]]),
            "modulator": SignalData.model_validate([[0.0, "envelope"], [0.5, "envelope + 1"]]),
        }
    )
    signal = SignalData.model_validate("2*modulator")

    expr = signal.to_sympy(context, end=2.0)

    assert isinstance(expr, sp.Piecewise)
    assert signal.evaluate(context, t=0.25) == pytest.approx(2.0)
    assert signal.evaluate(context, t=0.75) == pytest.approx(4.0)
    assert signal.evaluate(context, t=1.25) == pytest.approx(6.0)


def test_signal_open_ended_and_finite_horizon_piecewise_behavior():
    context = ExpressionContextData()
    signal = SignalData.model_validate([[1.0, 2.0]])

    open_expr = signal.to_sympy(context)
    finite_expr = signal.to_sympy(context, end=2.0)

    assert isinstance(open_expr, sp.Piecewise)
    assert signal.evaluate(context, t=3.0) == pytest.approx(2.0)
    assert sp.N(finite_expr.subs(TIME_SYMBOL, 3.0)).has(sp.nan)


def test_unknown_symbol_and_unknown_function_raise_clear_errors():
    context = ExpressionContextData()

    with pytest.raises(ValueError, match="unknown symbol"):
        SignalData.model_validate("missing_name + 1").to_sympy(context)

    with pytest.raises(ValueError, match="unknown function"):
        SignalData.model_validate("missing_fn(t)").to_sympy(context)


def test_cyclic_signal_references_raise_clear_errors():
    context = ExpressionContextData(
        signals={
            "a": SignalData.model_validate("b + 1"),
            "b": SignalData.model_validate("a + 1"),
        }
    )

    with pytest.raises(ValueError, match="cyclic signal reference"):
        context.signals["a"].to_sympy(context)
