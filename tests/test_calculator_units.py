"""Unit names people and models really write."""

import re

import pytest

from universal_agentic_framework.tools.calculator.tool import CalculatorTool


def _convert(value, from_unit, to_unit):
    return CalculatorTool()._run(operation="convert", value=value, from_unit=from_unit, to_unit=to_unit)


@pytest.mark.parametrize("value,from_unit,to_unit,expected", [
    (12, "km", "miles", 7.4564543068),
    (3, "Meilen", "Kilometer", 4.828032),
    (5, "inches", "centimeters", 12.7),
    (1, "Fuß", "cm", 30.48),
    (150, "pounds", "kilograms", 68.0388555),
    (150, "Pfund", "kg", 75),
    (2, "Tonnen", "kg", 2000),
    (3, "cups", "milliliters", 709.7647095),
    (36, "hours", "days", 1.5),
    (90, "Minuten", "Stunden", 1.5),
    (3, "Tage", "h", 72),
    (100, "km/h", "mph", 62.1371192237),
    (10, "meters per second", "km/h", 36),
    (120, "Kilometer pro Stunde", "m/s", 33.3333333333),
    (20, "Knoten", "kmh", 37.04),
    (2, "hectares", "m²", 20000),
    (100, "square feet", "Quadratmeter", 9.290304),
    (3, "km2", "ha", 300),
    (1, "m3", "liters", 1000),
    (500, "kcal", "kJ", 2092),
    (2, "kWh", "MJ", 7.2),
    (100, "°C", "°F", 212),
    (20, "degrees Celsius", "Kelvin", 293.15),
    (2, "Gigabytes", "MB", 2048),
])
def test_common_unit_names(value, from_unit, to_unit, expected):
    result = _convert(value, from_unit, to_unit)
    number = float(re.search(r" = (-?[\d.]+)", result).group(1))
    assert number == pytest.approx(expected, rel=1e-9), result


def test_ambiguous_units_say_which_one_was_used():
    assert "500 g" in _convert(1, "Pfund", "kg")
    assert "kcal" in _convert(250, "calories", "J")


def test_errors_name_the_real_reason():
    assert _convert(5, "km", "kg") == (
        "Error: 'km' measures length, 'kg' measures weight; they can't be converted into each other."
    )
    assert _convert(5, "km", "smoots").startswith("Error: Unknown unit 'smoots'. Known units: mm, cm, m, km")
    assert _convert(5, "km/kg", "m/s").startswith("Error: Unknown unit 'km/kg'")
