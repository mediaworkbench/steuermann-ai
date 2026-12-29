"""Calculator tool for mathematical operations."""

import ast
import math
import operator
import re
import statistics
from typing import Dict, List, Literal, Optional, Tuple, Union

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field
import structlog

logger = structlog.get_logger()


# Safe operator mapping for AST evaluation
_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# Python integers grow without bound, and computing a huge one stops every other request of
# the service: 1000000! takes seconds. 4000 digits is also about the most Python prints.
_MAX_RESULT_BITS = 13_000
_MAX_FACTORIAL = 1000


def _check_size(value):
    if isinstance(value, int) and value.bit_length() > _MAX_RESULT_BITS:
        raise ValueError("Result too large (more than about 3900 digits)")
    return value


def _factorial(n):
    if n > _MAX_FACTORIAL:
        raise ValueError(f"Factorial too large: {n} (max {_MAX_FACTORIAL})")
    return math.factorial(n)


# Safe math functions available in expressions
_SAFE_MATH_FUNCTIONS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "ceil": math.ceil,
    "floor": math.floor,
    "factorial": _factorial,
    "gcd": math.gcd,
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "inf": math.inf,
}

# Units by kind: factor to the first unit's base, and every name (English, German, short).
# Plural endings, upper case, dots and spaces don't matter (see _unit_key).
_UNIT_NAMES: Dict[str, Dict[float, str]] = {
    "length": {  # meters
        0.001: "mm millimeter millimetre",
        0.01: "cm centimeter centimetre zentimeter",
        1.0: "m meter metre",
        1000.0: "km kilometer kilometre",
        0.0254: "in inch zoll",
        0.3048: "ft foot feet fuss",
        0.9144: "yd yds yard",
        1609.344: "mi mile meile",
        1852.0: "nmi nauticalmile seemeile",
    },
    "weight": {  # grams
        0.001: "mg milligram milligramm",
        1.0: "g gram gramm",
        1000.0: "kg kgs kilo kilogram kilogramm",
        28.349523125: "oz ounce unze",
        453.59237: "lb lbs pound",
        500.0: "pfund",
        6350.29318: "stone",
        1_000_000.0: "t ton tonne",
    },
    "volume": {  # liters
        0.001: "ml milliliter millilitre",
        0.01: "cl centiliter centilitre zentiliter",
        0.1: "dl deciliter decilitre deziliter",
        1.0: "l liter litre",
        3.785411784: "gal gallon gallone",
        0.946352946: "qt quart",
        0.473176473: "pt pint",
        0.2365882365: "cup",
        0.0295735295625: "floz fluidounce",
        0.01478676478125: "tbsp tablespoon",
        0.00492892159375: "tsp teaspoon",
    },
    "time": {  # seconds
        0.001: "ms millisecond millisekunde",
        1.0: "s sec second sek sekunde",
        60.0: "min minute",
        3600.0: "h hr hrs hour std stunde",
        86400.0: "d day tag",
        604800.0: "week wk woche",
        2_592_000.0: "month monat",
        31_536_000.0: "year yr jahr",
    },
    "speed": {  # meters per second; other pairs such as "km/h" are worked out in _find_unit
        1000 / 3600: "kmh kph",
        0.44704: "mph",
        1852 / 3600: "kn kt knot knoten",
    },
    "area": {  # square meters; "m2", "square feet" etc. are worked out in _find_unit
        1.0: "qm sqm",
        1_000_000.0: "qkm sqkm",
        0.09290304: "sqft",
        100.0: "ar",
        10_000.0: "ha hectare hektar",
        4046.8564224: "ac acre",
    },
    "energy": {  # joules
        1.0: "j joule",
        1000.0: "kj kilojoule",
        1_000_000.0: "mj megajoule",
        4.184: "cal calorie kalorie",
        4184.0: "kcal kilocalorie kilokalorie",
        3600.0: "wh watthour wattstunde",
        3_600_000.0: "kwh kilowatthour kilowattstunde",
    },
    "data": {  # bytes
        0.125: "bit",
        1: "b byte",
        1024: "kb kib kilobyte",
        1024**2: "mb mib megabyte",
        1024**3: "gb gib gigabyte",
        1024**4: "tb tib terabyte",
    },
}
_UNITS: Dict[str, Tuple[str, float]] = {
    name: (kind, factor)
    for kind, factors in _UNIT_NAMES.items()
    for factor, names in factors.items()
    for name in names.split()
}
_TEMPERATURES = {"c": "celsius", "celsius": "celsius", "f": "fahrenheit", "fahrenheit": "fahrenheit",
                 "k": "kelvin", "kelvin": "kelvin"}
# Names that mean different things to different people: say which one was used.
_UNIT_NOTES = {
    "pfund": "1 Pfund = 500 g; the US/UK pound is 'lb'",
    "calorie": "1 calorie = 4.184 J; food calories are 'kcal'",
    "kalorie": "1 calorie = 4.184 J; food calories are 'kcal'",
}


def _unit_key(unit: str) -> str:
    """'Square Meters', 'm²' and '°C' in the spelling used for the lookup."""
    key = unit.casefold().replace("ß", "ss").replace("²", "2").replace("³", "3")
    key = re.sub(r"\b(?:per|pro|je)\b", "/", key)
    key = re.sub(r"[\s.^°_-]+", "", key)
    return re.sub(r"^(?:degrees?|grad)(?=.)", "", key)


def _singular(key: str) -> str:
    """The known name for a plural: miles, inches, Meilen, Tage."""
    if key in _UNITS or key in _TEMPERATURES or len(key) < 4:
        return key
    for ending in ("s", "es", "n", "en", "e"):
        if key.endswith(ending) and key[: -len(ending)] in _UNITS:
            return key[: -len(ending)]
    return key


def _find_unit(unit: str) -> Optional[Tuple[str, float, str]]:
    """(kind, factor, name) of a unit, or None if it is unknown."""
    key = _singular(_unit_key(unit))
    if key in _TEMPERATURES:
        return "temperature", 1.0, _TEMPERATURES[key]
    if key in _UNITS:
        return (*_UNITS[key], key)
    if "/" in key:  # km/h, meters per second
        distance, _, duration = key.partition("/")
        length, time = _UNITS.get(_singular(distance)), _UNITS.get(_singular(duration))
        if length and time and length[0] == "length" and time[0] == "time":
            return "speed", length[1] / time[1], key
        return None
    power = re.fullmatch(r"(?:(square|sq|quadrat)|(cubic|cu|kubik))(.+)|(.+)([23])", key)
    if power:
        square, cubic, base, short, exponent = power.groups()
        length = _UNITS.get(_singular(base or short))
        if length and length[0] == "length":
            if square or exponent == "2":
                return "area", length[1] ** 2, key
            return "volume", length[1] ** 3 * 1000, key  # a cubic meter has 1000 liters
    return None


_NUMBER = r"(?<![\w.,])\d+(?:[.,]\d+)*"
_UNIT_TEXT = r"[a-zäöüß°²³/]+\d?(?:\s[a-zäöüß/]+\d?)?"
_CONVERSIONS = (
    # "150 Pfund in kg", "20 °C to Fahrenheit"
    re.compile(rf"{_NUMBER}\s*(?P<source>{_UNIT_TEXT}?)\s+(?:in|into|to|nach|zu)\s+(?P<target>{_UNIT_TEXT})"),
    # "how many kg are 150 pounds", "wie viel Kilo sind 150 Pfund"
    re.compile(rf"(?:how many|how much|wie ?viele?)\s+(?P<target>{_UNIT_TEXT}?)\s+(?:is|are|in|sind|ist|hat|haben|ergeben)\s+{_NUMBER}\s*(?P<source>{_UNIT_TEXT})"),
)


def asks_unit_conversion(message: str) -> bool:
    """True when the message names a number with a unit and another unit of the same kind."""
    def kinds(text: str) -> set:
        words = text.split()
        return {unit[0] for unit in map(_find_unit, (" ".join(words), words[0])) if unit}

    return any(
        kinds(match["source"]) & kinds(match["target"])
        for pattern in _CONVERSIONS
        for match in pattern.finditer(message.casefold().replace("ß", "ss"))
    )


class CalculatorInput(BaseModel):
    """Input for calculator operations."""

    operation: Literal["evaluate", "convert", "statistics", "percentage"] = Field(
        default="evaluate",
        description="Operation to perform: 'evaluate' (math expression), 'convert' (unit conversion), 'statistics' (stats on a list), 'percentage' (percentage calculations)",
    )
    expression: Optional[str] = Field(
        default=None,
        description="Mathematical expression to evaluate (e.g., '2 + 3 * 4', 'sqrt(16)', '2**10')",
    )
    value: Optional[float] = Field(
        default=None,
        description="Numeric value for conversion or percentage operations",
    )
    from_unit: Optional[str] = Field(
        default=None, description="Source unit exactly as the user wrote it, never translated (e.g., 'km', 'pounds', 'Pfund', 'celsius'): 'Pfund' is not 'lb'"
    )
    to_unit: Optional[str] = Field(
        default=None, description="Target unit as the user wrote it (e.g., 'mi', 'kg', 'Pfund', 'fahrenheit')"
    )
    values: Optional[List[float]] = Field(
        default=None, description="List of numbers for statistical operations"
    )
    percentage: Optional[float] = Field(
        default=None, description="Percentage value for percentage calculations"
    )


class CalculatorTool(BaseTool):
    """Perform mathematical calculations, unit conversions, and statistics."""

    name: str = "calculator_tool"
    description: str = (
        "Perform mathematical calculations, unit conversions, and statistical operations. "
        "Use for arithmetic, algebra, percentages, unit conversions, or statistical analysis."
    )
    args_schema: type[BaseModel] = CalculatorInput

    # Config: injected by registry from tool.yaml / tools.yaml
    max_expression_length: int = 500
    precision: int = 10

    def _run(
        self,
        operation: str = "evaluate",
        expression: Optional[str] = None,
        value: Optional[float] = None,
        from_unit: Optional[str] = None,
        to_unit: Optional[str] = None,
        values: Optional[List[float]] = None,
        percentage: Optional[float] = None,
        **kwargs,
    ) -> str:
        """Execute calculator operation."""
        try:
            if operation == "evaluate":
                return self._evaluate(expression)
            elif operation == "convert":
                return self._convert(value, from_unit, to_unit)
            elif operation == "statistics":
                return self._statistics(values)
            elif operation == "percentage":
                return self._percentage(value, percentage)
            else:
                return f"Unknown operation '{operation}'. Available: evaluate, convert, statistics, percentage"
        except Exception as e:
            logger.error("Calculator operation failed", error=str(e), operation=operation)
            return f"Error: {str(e)}"

    async def _arun(self, **kwargs) -> str:
        """Async execution (uses sync implementation)."""
        return self._run(**kwargs)

    # ── Expression evaluation (sandboxed AST) ─────────────────────────

    def _evaluate(self, expression: Optional[str]) -> str:
        """Safely evaluate a mathematical expression using AST parsing."""
        if not expression:
            return "Error: No expression provided. Example: '2 + 3 * 4' or 'sqrt(16)'"

        if len(expression) > self.max_expression_length:
            return f"Error: Expression too long ({len(expression)} chars, max {self.max_expression_length})"

        logger.info("Evaluating expression", expression=expression)

        try:
            result = self._safe_eval(expression)
            if isinstance(result, list):
                return (
                    f"Error: '{expression}' is a list, not a number. "
                    "Use a point for decimals (3.5, not 3,5) and no thousands separators."
                )
            # Format result
            if isinstance(result, float):
                formatted = self._format(result)
            elif isinstance(result, complex):
                formatted = f"{result.real:.{self.precision}f} + {result.imag:.{self.precision}f}i"
                formatted = formatted.replace(".0 ", " ").rstrip("0").rstrip(".")
            else:
                formatted = str(result)

            return f"Result: {expression} = {formatted}"
        except ZeroDivisionError:
            return "Error: Division by zero"
        except (ValueError, TypeError, OverflowError) as e:
            return f"Error: {str(e)}"
        except Exception as e:
            logger.warning("Expression evaluation failed", expression=expression, error=str(e))
            return f"Error: Could not evaluate '{expression}': {str(e)}"

    def _format(self, value: float) -> str:
        """A number without trailing zeros; very small ones in scientific notation, because
        a fixed number of decimals would show them as 0."""
        if value != 0 and abs(value) < 10 ** -(self.precision // 2):
            return f"{value:.{self.precision}g}"
        text = f"{value:.{self.precision}f}"
        return text.rstrip("0").rstrip(".") if "." in text else text

    def _safe_eval(self, expression: str) -> Union[int, float]:
        """Parse and evaluate expression using AST — no exec/eval."""
        # Normalize common math notation
        expr = expression.strip()
        expr = expr.replace("^", "**")  # Caret → power
        expr = expr.replace("×", "*").replace("÷", "/")  # Unicode operators
        expr = re.sub(r"\b(\d+)!(?!=)", r"factorial(\1)", expr)  # 5! → factorial(5)

        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as e:
            raise ValueError(f"Invalid expression syntax: {e}")

        return self._eval_node(tree.body)

    def _eval_node(self, node: ast.AST) -> Union[int, float]:
        """Recursively evaluate AST nodes."""
        # Numeric literal
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value

        # Unary operator (e.g., -5)
        if isinstance(node, ast.UnaryOp):
            op = _SAFE_OPERATORS.get(type(node.op))
            if op is None:
                raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
            return op(self._eval_node(node.operand))

        # Binary operator (e.g., 2 + 3)
        if isinstance(node, ast.BinOp):
            op = _SAFE_OPERATORS.get(type(node.op))
            if op is None:
                raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            # Safety: limit power to prevent huge computations
            if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > 1000:
                raise ValueError(f"Exponent too large: {right} (max 1000)")
            if isinstance(node.op, ast.Pow) and isinstance(left, int) and isinstance(right, int):
                if left.bit_length() * right > 2 * _MAX_RESULT_BITS:  # before computing it
                    raise ValueError("Result too large (more than about 3900 digits)")
            return _check_size(op(left, right))

        # Function call (e.g., sqrt(16))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only named function calls are allowed")
            func_name = node.func.id
            if func_name not in _SAFE_MATH_FUNCTIONS:
                raise ValueError(f"Unknown function: {func_name}")
            func = _SAFE_MATH_FUNCTIONS[func_name]
            # Constants like pi, e are not callable
            if not callable(func):
                raise ValueError(f"'{func_name}' is a constant, not a function. Use it directly: {func_name}")
            args = [self._eval_node(arg) for arg in node.args]
            return _check_size(func(*args))

        # Name (constants: pi, e, tau, inf)
        if isinstance(node, ast.Name):
            if node.id in _SAFE_MATH_FUNCTIONS:
                val = _SAFE_MATH_FUNCTIONS[node.id]
                if not callable(val):
                    return val
                raise ValueError(f"'{node.id}' is a function — use it as {node.id}()")
            raise ValueError(f"Unknown variable: {node.id}")

        # List literal (for functions like max, min, sum)
        if isinstance(node, ast.List):
            return [self._eval_node(elt) for elt in node.elts]

        # Tuple (treated as list)
        if isinstance(node, ast.Tuple):
            return [self._eval_node(elt) for elt in node.elts]

        raise ValueError(f"Unsupported expression element: {type(node).__name__}")

    # ── Unit conversion ───────────────────────────────────────────────

    def _convert(
        self, value: Optional[float], from_unit: Optional[str], to_unit: Optional[str]
    ) -> str:
        """Convert between units."""
        if value is None or from_unit is None or to_unit is None:
            return "Error: Conversion requires 'value', 'from_unit', and 'to_unit'. Example: value=100, from_unit='km', to_unit='mi'"

        logger.info("Unit conversion", value=value, from_unit=from_unit, to_unit=to_unit)

        source, target = _find_unit(from_unit), _find_unit(to_unit)
        for unit, found in ((from_unit, source), (to_unit, target)):
            if found is None:
                known = ", ".join(names.split()[0] for f in _UNIT_NAMES.values() for names in f.values())
                return f"Error: Unknown unit '{unit}'. Known units: {known}, C, F, K, and forms like m2, m3 and km/h."
        if source[0] != target[0]:
            return f"Error: '{from_unit}' measures {source[0]}, '{to_unit}' measures {target[0]}; they can't be converted into each other."
        if source[0] == "temperature":
            return self._convert_temperature(value, from_unit, to_unit, source[2], target[2])

        formatted = self._format(value * source[1] / target[1])
        notes = [_UNIT_NOTES[name] for name in dict.fromkeys((source[2], target[2])) if name in _UNIT_NOTES]
        note = f" ({'; '.join(notes)})" if notes else ""
        return f"Result: {value} {from_unit} = {formatted} {to_unit}{note}"

    def _convert_temperature(
        self, value: float, from_unit: str, to_unit: str, from_type: str, to_type: str
    ) -> str:
        """Handle temperature conversions (non-linear)."""
        if from_type == to_type:
            return f"Result: {value} {from_unit} = {value} {to_unit} (same unit)"

        # Convert to Celsius first
        if from_type == "celsius":
            celsius = value
        elif from_type == "fahrenheit":
            celsius = (value - 32) * 5 / 9
        else:
            celsius = value - 273.15

        # Convert from Celsius to target
        if to_type == "celsius":
            result = celsius
        elif to_type == "fahrenheit":
            result = celsius * 9 / 5 + 32
        else:
            result = celsius + 273.15

        formatted = self._format(result)
        return f"Result: {value} {from_unit} = {formatted} {to_unit}"

    # ── Statistics ────────────────────────────────────────────────────

    def _statistics(self, values: Optional[List[float]]) -> str:
        """Compute descriptive statistics for a list of numbers."""
        if not values or len(values) == 0:
            return "Error: Provide a list of numbers. Example: values=[1, 2, 3, 4, 5]"

        logger.info("Computing statistics", count=len(values))

        n = len(values)
        mean = statistics.mean(values)
        total = sum(values)
        minimum = min(values)
        maximum = max(values)

        lines = [
            f"Statistics for {n} values:",
            f"• Sum: {total}",
            f"• Mean: {self._format(mean)}",
            f"• Min: {minimum}",
            f"• Max: {maximum}",
            f"• Range: {maximum - minimum}",
        ]

        if n >= 2:
            median = statistics.median(values)
            stdev = statistics.stdev(values)
            variance = statistics.variance(values)
            lines.extend(
                [
                    f"• Median: {median}",
                    f"• Std Dev: {self._format(stdev)}",
                    f"• Variance: {self._format(variance)}",
                ]
            )

        if n >= 3:
            try:
                mode = statistics.mode(values)
                lines.append(f"• Mode: {mode}")
            except statistics.StatisticsError:
                lines.append("• Mode: No unique mode")

        return "\n".join(lines)

    # ── Percentage calculations ───────────────────────────────────────

    def _percentage(self, value: Optional[float], percentage: Optional[float]) -> str:
        """Perform percentage calculations."""
        if value is None or percentage is None:
            return "Error: Provide both 'value' and 'percentage'. Example: value=200, percentage=15"

        logger.info("Percentage calculation", value=value, percentage=percentage)

        pct_of = value * percentage / 100
        increase = value * (1 + percentage / 100)
        decrease = value * (1 - percentage / 100)

        _fmt = self._format

        return (
            f"Percentage calculations for {percentage}% of {value}:\n"
            f"• {percentage}% of {value} = {_fmt(pct_of)}\n"
            f"• {value} + {percentage}% = {_fmt(increase)}\n"
            f"• {value} - {percentage}% = {_fmt(decrease)}"
        )
