"""Compatibility checks for the factory's extracted site data."""

from autokernel.controller import _site_pins
from autokernel.controller import discovery_deployment_factory as factory


def test_factory_reexports_site_pins_by_identity():
    pins = {name for name in vars(_site_pins) if name.startswith("_") and name.isupper()}
    assert pins
    for name in sorted(pins | {"_dispatch_census", "_resolve_site_critic_wrapper"}):
        assert getattr(factory, name) is getattr(_site_pins, name), name
    assert factory._SITE_CRITIC_WRAPPER == _site_pins._resolve_site_critic_wrapper()


def test_extracted_census_preserves_sealed_registry(monkeypatch):
    digests = {
        _site_pins._PROFILE_TRACE_RECEIPT: _site_pins._PROFILE_TRACE_RECEIPT_SHA256,
        _site_pins._PROFILE_TRACE_CSV: _site_pins._PROFILE_TRACE_CSV_SHA256,
        _site_pins._PROFILE_V3_TRACE_CSV: _site_pins._PROFILE_V3_TRACE_CSV_SHA256,
        _site_pins._PROFILE_V3_AGENT_CSV: _site_pins._PROFILE_V3_AGENT_CSV_SHA256,
    }
    monkeypatch.setattr(factory, "_digest_regular", lambda path, label: digests[path])
    assert factory._template_registry().registry_sha256 == (
        "61a18e501257ee2ff1604a936b912089f7b09e200e7f3ce18f5ed79127c6680a"
    )
