from __future__ import annotations

from pathlib import Path

import yaml


def test_ingestion_service_includes_required_core_config_env_vars() -> None:
    compose_path = Path(__file__).resolve().parents[1] / "docker-compose.yml"
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))

    ingestion = compose["services"]["ingestion"]
    environment = ingestion.get("environment") or []
    assert isinstance(environment, list)

    env_keys = {
        item.split("=", 1)[0].strip()
        for item in environment
        if isinstance(item, str) and "=" in item
    }

    # These variables are required so `load_core_config()` can substitute placeholders
    # in config/core.yaml without falling back to defaults in ingestion startup.
    assert "PROFILE_ID" in env_keys
    assert "LLM_PROVIDERS_LMSTUDIO_API_BASE" in env_keys
    assert "LLM_PROVIDERS_OLLAMA_API_BASE" in env_keys
    assert "LLM_PROVIDERS_OPENROUTER_API_BASE" in env_keys


def _environment(service: str) -> dict[str, str]:
    compose_path = Path(__file__).resolve().parents[1] / "docker-compose.yml"
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    return dict(item.split("=", 1) for item in compose["services"][service]["environment"])


def test_provider_key_reaches_every_service_that_loads_the_profile() -> None:
    for service in ("langgraph", "fastapi", "ingestion"):
        assert "OPENAI_API_KEY" in _environment(service), service


def test_upload_limits_default_to_the_documented_10_mb() -> None:
    environment = _environment("fastapi")
    for name in ("CHAT_ATTACHMENTS_MAX_FILE_BYTES", "WORKSPACE_MAX_FILE_BYTES"):
        assert environment[name] == f"${{{name}:-10485760}}"
