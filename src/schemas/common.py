from __future__ import annotations

import re
from typing import Any, Mapping, TypeAlias

import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, RootModel, model_serializer, model_validator
from sympy.core.function import AppliedUndef
from sympy.parsing.sympy_parser import parse_expr, standard_transformations


Piece: TypeAlias = float | str
TimeLike: TypeAlias = float | int

TIME_SYMBOL = sp.Symbol("t", real=True)
PARSE_TRANSFORMATIONS = standard_transformations
SYMPY_GLOBALS = {
    "__builtins__": {},
    "Float": sp.Float,
    "Function": sp.Function,
    "Integer": sp.Integer,
    "Rational": sp.Rational,
    "Symbol": sp.Symbol,
}
SYMPY_BUILTINS = {
    "Abs": sp.Abs,
    "E": sp.E,
    "Max": sp.Max,
    "Min": sp.Min,
    "cos": sp.cos,
    "exp": sp.exp,
    "log": sp.log,
    "pi": sp.pi,
    "sin": sp.sin,
    "sqrt": sp.sqrt,
    "tan": sp.tan,
}


def _to_sympy_number(value: TimeLike | float) -> sp.Expr:
    return sp.Float(float(value))


def _coerce_sympy_expr(value: Any) -> sp.Expr:
    if isinstance(value, sp.Expr):
        return value
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        return _to_sympy_number(value)
    raise TypeError(f"cannot convert {value!r} to a SymPy expression")


class SignalSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: float = Field(ge=0)
    value: Piece

    @model_validator(mode="before")
    @classmethod
    def coerce_segment(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            if len(value) != 2:
                raise ValueError("signal segment must have exactly two items")
            return {"start": value[0], "value": value[1]}
        return value

    @model_serializer(mode="plain")
    def serialize(self) -> list[float | str]:
        return [self.start, self.value]


SignalRoot: TypeAlias = Piece | list[SignalSegment]


class Signal(RootModel[SignalRoot]):
    root: SignalRoot

    @model_validator(mode="after")
    def validate_signal(self) -> "Signal":
        if not isinstance(self.root, list):
            return self

        if not self.root:
            raise ValueError("piecewise signal must not be empty")

        starts = [segment.start for segment in self.root]
        if starts != sorted(starts):
            raise ValueError("segment times must be increasing")

        if len(set(starts)) != len(starts):
            raise ValueError("duplicate segment start times are not allowed")

        if starts[0] < 0:
            raise ValueError("segment start times must be >= 0")

        return self

    @property
    def is_piecewise(self) -> bool:
        return isinstance(self.root, list)

    @property
    def segments(self) -> list[SignalSegment]:
        if not isinstance(self.root, list):
            raise TypeError("scalar signal does not have segments")
        return self.root

    @property
    def last_segment_start(self) -> float | None:
        if not self.is_piecewise:
            return None
        return self.segments[-1].start

    def _piece_to_sympy(
        self,
        piece: Piece,
        context: ExpressionContext,
        *,
        end: float | None,
        signal_stack: tuple[str, ...],
    ) -> sp.Expr:
        if isinstance(piece, str):
            return context.parse_expression(piece, end=end, signal_stack=signal_stack)
        return _to_sympy_number(piece)

    def to_sympy(
        self,
        context: ExpressionContext | None = None,
        *,
        end: float | None = None,
        signal_stack: tuple[str, ...] = (),
    ) -> sp.Expr:
        context = context or ExpressionContext()

        if not self.is_piecewise:
            return sp.piecewise_fold(
                self._piece_to_sympy(self.root, context, end=end, signal_stack=signal_stack)
            )

        branches: list[tuple[sp.Expr, sp.Expr | bool]] = []
        for index, segment in enumerate(self.segments):
            next_start = self.segments[index + 1].start if index + 1 < len(self.segments) else None
            branch_end = next_start if next_start is not None else end
            branch_expr = self._piece_to_sympy(
                segment.value,
                context,
                end=branch_end,
                signal_stack=signal_stack,
            )

            lower_bound = TIME_SYMBOL >= _to_sympy_number(segment.start)
            if next_start is not None:
                condition = sp.And(lower_bound, TIME_SYMBOL < _to_sympy_number(next_start))
            elif end is not None:
                condition = sp.And(lower_bound, TIME_SYMBOL < _to_sympy_number(end))
            else:
                condition = lower_bound

            branches.append((branch_expr, condition))

        branches.append((sp.nan, True))
        return sp.piecewise_fold(sp.Piecewise(*branches))

    def evaluate(
        self,
        context: ExpressionContext | None = None,
        *,
        t: float,
    ) -> float:
        expr = self.to_sympy(context)
        realized = sp.N(expr.subs(TIME_SYMBOL, _to_sympy_number(t)))
        if getattr(realized, "free_symbols", set()):
            unresolved = ", ".join(sorted(symbol.name for symbol in realized.free_symbols))
            raise ValueError(f"signal evaluation left unresolved symbols: {unresolved}")
        return float(realized)


class FunctionDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    args: list[str]
    expr: str

    @model_validator(mode="after")
    def validate_args(self) -> "FunctionDef":
        if len(set(self.args)) != len(self.args):
            raise ValueError("function args must be unique")
        return self

    def to_sympy(
        self,
        context: ExpressionContext,
        arguments: tuple[Any, ...],
        *,
        end: float | None = None,
        signal_stack: tuple[str, ...] = (),
    ) -> sp.Expr:
        if len(arguments) != len(self.args):
            raise ValueError(
                f"function expects {len(self.args)} args but got {len(arguments)}"
            )

        bindings = {
            name: _coerce_sympy_expr(argument)
            for name, argument in zip(self.args, arguments)
        }
        return context.parse_expression(
            self.expr,
            end=end,
            local_symbols=bindings,
            signal_stack=signal_stack,
        )


class ExpressionContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expression_language: str = "fvmath-1"
    constants: dict[str, float] = Field(default_factory=dict)
    variables: dict[str, float] = Field(default_factory=dict)
    functions: dict[str, FunctionDef] = Field(default_factory=dict)
    signals: dict[str, Signal] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_language(self) -> "ExpressionContext":
        if self.expression_language != "fvmath-1":
            raise ValueError("expression_context.expression_language must be 'fvmath-1'")
        return self

    def _function_callable(
        self,
        name: str,
        *,
        end: float | None,
        signal_stack: tuple[str, ...],
    ):
        function = self.functions[name]

        def call(*arguments: Any) -> sp.Expr:
            return function.to_sympy(
                self,
                arguments,
                end=end,
                signal_stack=signal_stack,
            )

        return call

    def _build_parse_locals(
        self,
        *,
        end: float | None,
        local_symbols: Mapping[str, Any] | None,
        signal_stack: tuple[str, ...],
    ) -> tuple[dict[str, Any], set[sp.Symbol]]:
        parse_locals: dict[str, Any] = dict(SYMPY_BUILTINS)
        parse_locals["t"] = TIME_SYMBOL

        allowed_symbols: set[sp.Symbol] = {TIME_SYMBOL}
        for name, value in (local_symbols or {}).items():
            expr = _coerce_sympy_expr(value)
            parse_locals[name] = expr
            allowed_symbols.update(expr.free_symbols)

        for name in self.functions:
            if name not in parse_locals:
                parse_locals[name] = self._function_callable(
                    name,
                    end=end,
                    signal_stack=signal_stack,
                )

        for name, value in self.variables.items():
            if name not in parse_locals and name not in self.signals:
                parse_locals[name] = _to_sympy_number(value)

        for name, value in self.constants.items():
            if name not in parse_locals and name not in self.signals:
                parse_locals[name] = _to_sympy_number(value)

        return parse_locals, allowed_symbols

    def resolve_signal(
        self,
        name: str,
        *,
        end: float | None = None,
        signal_stack: tuple[str, ...] = (),
    ) -> sp.Expr:
        if name in signal_stack:
            cycle = " -> ".join((*signal_stack, name))
            raise ValueError(f"cyclic signal reference detected: {cycle}")

        if name not in self.signals:
            raise ValueError(f"unknown signal '{name}'")

        return self.signals[name].to_sympy(
            self,
            end=end,
            signal_stack=(*signal_stack, name),
        )

    def parse_expression(
        self,
        expr: str,
        *,
        end: float | None = None,
        local_symbols: Mapping[str, Any] | None = None,
        signal_stack: tuple[str, ...] = (),
    ) -> sp.Expr:
        parse_locals, allowed_symbols = self._build_parse_locals(
            end=end,
            local_symbols=local_symbols,
            signal_stack=signal_stack,
        )

        try:
            parsed = parse_expr(
                expr,
                local_dict=parse_locals,
                global_dict=SYMPY_GLOBALS,
                transformations=PARSE_TRANSFORMATIONS,
            )
        except Exception as exc:
            raise ValueError(f"invalid expression '{expr}': {exc}") from exc

        unknown_functions = sorted(
            {
                undef.func.__name__
                for undef in parsed.atoms(AppliedUndef)
                if undef.func.__name__ not in self.functions
            }
        )
        if unknown_functions:
            joined = ", ".join(unknown_functions)
            raise ValueError(f"unknown function(s) in expression '{expr}': {joined}")

        signal_symbols = sorted(
            {symbol for symbol in parsed.free_symbols if symbol.name in self.signals},
            key=lambda symbol: symbol.name,
        )
        for symbol in signal_symbols:
            parsed = parsed.subs(
                symbol,
                self.resolve_signal(
                    symbol.name,
                    end=end,
                    signal_stack=signal_stack,
                ),
            )

        unknown_symbols = sorted(
            {
                symbol.name
                for symbol in parsed.free_symbols
                if symbol not in allowed_symbols and symbol.name not in self.signals
            }
        )
        if unknown_symbols:
            joined = ", ".join(unknown_symbols)
            raise ValueError(f"unknown symbol(s) in expression '{expr}': {joined}")

        return sp.piecewise_fold(parsed)


class TokenSpan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_span(self) -> "TokenSpan":
        if self.end < self.start:
            raise ValueError("token span end must be >= start")
        return self


class ExplicitTokenizedLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    token_spans: list[TokenSpan]
    time_indices: list[float]

    @model_validator(mode="after")
    def validate_line(self) -> "ExplicitTokenizedLine":
        if not self.text:
            raise ValueError("text must not be empty")
        if not self.token_spans:
            raise ValueError("explicit-tokenized line must contain at least one token span")
        if len(self.time_indices) != len(self.token_spans):
            raise ValueError("time_indices length must equal token_spans length")

        spans = [(s.start, s.end) for s in self.token_spans]
        if spans != sorted(spans):
            raise ValueError("token spans must be ordered")

        prev_end = -1
        for span in self.token_spans:
            if span.end > len(self.text):
                raise ValueError("token span exceeds text length")
            if span.start < prev_end:
                raise ValueError("token spans must not overlap")
            prev_end = span.end

        if self.time_indices != sorted(self.time_indices):
            raise ValueError("time_indices must be nondecreasing")
        if any(t < 0 for t in self.time_indices):
            raise ValueError("time indices must be >= 0")

        return self


class WordTokenizedLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    time_indices: list[float]

    @model_validator(mode="after")
    def validate_line(self) -> "WordTokenizedLine":
        if not self.text:
            raise ValueError("text must not be empty")

        tokens = re.findall(r"\w+", self.text)
        if not tokens:
            raise ValueError("word-tokenized line must contain at least one token")

        if len(self.time_indices) != len(tokens):
            raise ValueError("time_indices length must equal number of \\w+ tokens")

        if self.time_indices != sorted(self.time_indices):
            raise ValueError("time_indices must be nondecreasing")
        if any(t < 0 for t in self.time_indices):
            raise ValueError("time indices must be >= 0")

        return self


class ExplicitSubtitleGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    tokenization: str = "explicit"
    lines: list[ExplicitTokenizedLine]

    @model_validator(mode="after")
    def validate_group(self) -> "ExplicitSubtitleGroup":
        if self.tokenization != "explicit":
            raise ValueError("explicit subtitle group tokenization must be 'explicit'")
        if not self.lines:
            raise ValueError("subtitle group must contain at least one line")
        return self


class WordSubtitleGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    tokenization: str = "words"
    lines: list[WordTokenizedLine]

    @model_validator(mode="after")
    def validate_group(self) -> "WordSubtitleGroup":
        if self.tokenization != "words":
            raise ValueError("word subtitle group tokenization must be 'words'")
        if not self.lines:
            raise ValueError("subtitle group must contain at least one line")
        return self


SubtitleGroup: TypeAlias = ExplicitSubtitleGroup | WordSubtitleGroup


class SubtitleBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: float = Field(ge=0)
    end: float = Field(ge=0)
    blocks: list[SubtitleGroup]

    @model_validator(mode="after")
    def validate_block(self) -> "SubtitleBlock":
        if self.end < self.start:
            raise ValueError("subtitle block end must be >= start")
        if not self.blocks:
            raise ValueError("subtitle block must contain at least one subtitle group")
        return self


class ChunkMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tags: list[str] = Field(default_factory=list)
    attrs: dict[str, Any] = Field(default_factory=dict)


class ChunkProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_chunk_id: str | None = None
    source_document: str | None = None
    stage: str | None = None


class CommonChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    speaker: str
    start: float = Field(ge=0)
    duration: float = Field(gt=0)
    metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)
    subtitles: list[SubtitleBlock] = Field(default_factory=list)
    provenance: ChunkProvenance | None = None

    @model_validator(mode="after")
    def validate_common_chunk(self) -> "CommonChunk":
        for subtitle in self.subtitles:
            if subtitle.start > self.duration or subtitle.end > self.duration:
                raise ValueError("subtitle block extends beyond chunk duration")

            for group in subtitle.blocks:
                for line in group.lines:
                    for t in line.time_indices:
                        if t < subtitle.start or t > subtitle.end:
                            raise ValueError(
                                "subtitle time index must lie within its subtitle block"
                            )

        return self
