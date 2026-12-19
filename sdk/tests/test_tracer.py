
from unittest.mock import MagicMock, patch

import pytest

from llm_obs.tracer import configure, _shutdown_provider


def test_configure_registers_atexit_cleanup() -> None:
    with (
        patch("llm_obs.tracer.atexit.register") as mock_register,
        patch("llm_obs.tracer.OTLPSpanExporter"),
    ):
        configure()

        registered_functions = [
            call.args[0] for call in mock_register.call_args_list
        ]

        assert any(
            function.__name__ == "_shutdown_provider"
            for function in registered_functions
        )


def test_shutdown_provider_flushes_and_shuts_down() -> None:
    provider = MagicMock()

    _shutdown_provider(provider)

    provider.force_flush.assert_called_once()
    provider.shutdown.assert_called_once()


def test_configure_skips_duplicate_provider_setup() -> None:
    from opentelemetry.sdk.trace import TracerProvider

    existing = TracerProvider()
    with (
        patch("llm_obs.tracer.trace.get_tracer_provider", return_value=existing),
        patch("llm_obs.tracer.atexit.register") as mock_register,
        patch("llm_obs.tracer.OTLPSpanExporter") as mock_exporter,
    ):
        configure()

        mock_exporter.assert_not_called()
        mock_register.assert_not_called()


def test_shutdown_provider_still_shuts_down_if_flush_raises() -> None:
    provider = MagicMock()
    provider.force_flush.side_effect = RuntimeError("flush failed")

    with pytest.raises(RuntimeError, match="flush failed"):
        _shutdown_provider(provider)

    provider.shutdown.assert_called_once()


def test_configure_passes_service_name_and_endpoint() -> None:
    from opentelemetry.sdk.trace import TracerProvider

    with (
        patch("llm_obs.tracer.trace.get_tracer_provider", return_value=MagicMock()),
        patch("llm_obs.tracer.trace.set_tracer_provider") as mock_set,
        patch("llm_obs.tracer.atexit.register"),
        patch("llm_obs.tracer.OTLPSpanExporter") as mock_exporter,
    ):
        configure(service_name="svc-x", otlp_endpoint="http://collector:4317")

        mock_exporter.assert_called_once_with(
            endpoint="http://collector:4317", insecure=True
        )
        provider = mock_set.call_args.args[0]
        assert isinstance(provider, TracerProvider)
        assert provider.resource.attributes["service.name"] == "svc-x"
