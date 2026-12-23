import pytest

from leanpass import plugin_registry


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch):
    # Registrations in one test must not affect other tests or installed plugins.
    monkeypatch.setattr(plugin_registry, "_REGISTRY", {})


def test_register_and_retrieve_op():
    def double(value):
        return value * 2

    plugin_registry.register_op("double", double)

    assert plugin_registry.get_op("double") is double
    assert plugin_registry.get_op("double")(3) == 6


def test_duplicate_registration_preserves_original():
    def original(value):
        return value + 1

    def replacement(value):
        return value - 1

    plugin_registry.register_op("custom", original)

    with pytest.raises(ValueError, match="custom.*already registered"):
        plugin_registry.register_op("custom", replacement)

    assert plugin_registry.get_op("custom") is original
    assert plugin_registry.get_op("custom")(3) == 4


def test_op_decorator_registers_and_returns_function():
    @plugin_registry.op("double")
    def double(value):
        return value * 2

    assert plugin_registry.get_op("double") is double
    assert double(3) == 6


def test_duplicate_decorator_preserves_original():
    @plugin_registry.op("custom")
    def original(value):
        return value + 1

    with pytest.raises(ValueError, match="custom.*already registered"):
        @plugin_registry.op("custom")
        def replacement(value):
            return value - 1

    assert plugin_registry.get_op("custom") is original


def test_missing_op_has_helpful_error():
    with pytest.raises(KeyError, match="missing.*not found"):
        plugin_registry.get_op("missing")
