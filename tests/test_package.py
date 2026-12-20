import pathlib
import runpy
import warnings

import pytest

import divergence

EXAMPLES = sorted((pathlib.Path(__file__).resolve().parents[1] / "examples").glob("*_example.py"))


def test_public_api_and_version():
    assert divergence.__all__ == ["futures", "options", "swaps", "performance", "crypto"]
    for name in divergence.__all__:
        assert hasattr(divergence, name)
    assert divergence.__version__


@pytest.mark.parametrize("module", ["futures", "options", "swaps", "performance", "crypto"])
def test_star_import_of_every_subpackage_works(module):
    ns = {}
    exec(f"from divergence.{module} import *", ns)
    sub = getattr(divergence, module)
    for name in sub.__all__:
        assert name in ns, f"{name} listed in __all__ but missing"


def test_no_public_name_collisions_between_submodules():
    seen = {}
    for pkg in (divergence.futures, divergence.options, divergence.swaps, divergence.performance,
                divergence.crypto):
        for name in pkg.__all__:
            if name in {"pricing", "hedging", "strategies"}:
                continue
            assert name not in seen, f"{name} exported by both {seen[name]} and {pkg.__name__}"
            seen[name] = pkg.__name__


def test_readme_examples_run():
    from divergence.futures.pricing import calculate_gaussian_price
    from divergence.options.hedging import delta_hedging
    from divergence.options.pricing import black_scholes

    assert delta_hedging(100, 100, 1, 0.05, 0.2, "call", 100000, black_scholes) == pytest.approx(-6093.7329, abs=1e-3)
    assert f"{calculate_gaussian_price(75, 0.2, 1):.2f}" == "75.00"


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_examples_run_cleanly(path, capsys):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        runpy.run_path(str(path), run_name="__main__")
    assert capsys.readouterr().out.strip()
