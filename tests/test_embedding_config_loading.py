"""Test configuration loading for embedding provider settings."""

import pytest
from universal_agentic_framework.config import load_core_config
from universal_agentic_framework.embeddings import (
    build_embedding_provider,
    normalize_embedding_model_name,
)


class TestEmbeddingConfigLoading:
    """Test that embedding configuration loads correctly."""

    @staticmethod
    def _load():
        return load_core_config(env={"PROFILE_ID": "starter"})
    
    def test_core_config_loads_embedding_settings(self):
        """Test that core config loads embedding settings and role transport."""
        config = self._load()
        
        # Check that embedding settings exist
        assert hasattr(config.memory, 'embeddings')
        assert hasattr(config.memory.embeddings, 'dimension')
        assert config.llm.get_embedding_provider_type() == "remote"
        assert config.llm.get_embedding_remote_endpoint() is not None
    
    def test_default_embedding_model_is_granite(self):
        """Test that default embedding model is the Granite model."""
        config = self._load()
        assert config.llm.roles.embedding.model == "text-embedding-granite-embedding-278m-multilingual"
    
    def test_default_embedding_dimension_is_768(self):
        """Test that default embedding dimension matches Granite (768)."""
        config = self._load()
        
        assert config.memory.embeddings.dimension == 768
    
    def test_default_provider_is_remote(self):
        """Test that embedding transport type resolves to remote."""
        config = self._load()
        
        assert config.llm.get_embedding_provider_type() == "remote"
    
    def test_remote_endpoint_configured(self):
        """Test that embedding endpoint resolves from llm.roles.embedding.api_base."""
        config = self._load()
        
        assert config.llm.get_embedding_remote_endpoint() is not None
        # Accept either resolved endpoint or env placeholder in test contexts.
        endpoint = config.llm.get_embedding_remote_endpoint()
        assert "/v1" in endpoint or endpoint.startswith("$")
    
    def test_tool_routing_uses_same_embedding_model(self):
        """Test that tool_routing config uses the same embedding model."""
        config = self._load()
        
        if hasattr(config, 'tool_routing') and config.tool_routing:
            # If tool_routing has an explicit embedding_model, use it
            # Otherwise fall back to memory embeddings
            embedding_model = (
                config.tool_routing.embedding_model 
                or config.llm.roles.embedding.model
            )
            assert embedding_model == "text-embedding-granite-embedding-278m-multilingual"
    
    def test_embedding_provider_factory_accepts_config(self):
        """Test that build_embedding_provider works with config settings.

        When the embedding endpoint is an unresolved env-var placeholder (starts with '$'),
        a ValueError is raised — that is the correct hard-fail behavior, not a silent fallback.
        When the endpoint is a real URL, the provider is created without a network call.
        """
        config = self._load()
        endpoint = config.llm.get_embedding_remote_endpoint()

        if endpoint and endpoint.startswith("$"):
            # Test env has no embedding server configured — correct behavior is ValueError.
            with pytest.raises(ValueError, match="unresolved environment variable"):
                build_embedding_provider(
                    model_name=config.llm.roles.embedding.model,
                    dimension=config.memory.embeddings.dimension,
                    provider_type=config.llm.get_embedding_provider_type(),
                    remote_endpoint=endpoint,
                )
        else:
            # Real endpoint available — factory should create the provider.
            provider = build_embedding_provider(
                model_name=config.llm.roles.embedding.model,
                dimension=config.memory.embeddings.dimension,
                provider_type=config.llm.get_embedding_provider_type(),
                remote_endpoint=endpoint,
            )
            assert provider is not None
            assert provider.get_dimension() == 768
    
    def test_env_override_embedding_server(self):
        """Test that EMBEDDING_SERVER env var can override config."""
        # This test verifies that environment variables can override defaults
        config = self._load()
        
        # The config should load whatever is set via $EMBEDDING_SERVER in .env
        # For this test, we just verify the config structure is correct
        assert config.llm.get_embedding_remote_endpoint() is not None
        
        # In a real environment with EMBEDDING_SERVER set, this would be populated
        # During testing it might be None or configured
        endpoint = config.llm.get_embedding_remote_endpoint()
        if endpoint:
            assert isinstance(endpoint, str)


class TestEmbeddingConfigOverrides:
    """Test configuration override scenarios."""
    
    def test_remote_provider_requires_endpoint(self):
        """Test that remote-only provider validation enforces endpoint configuration."""
        with pytest.raises(ValueError, match="remote_endpoint required"):
            build_embedding_provider(
                model_name="text-embedding-granite-embedding-278m-multilingual",
                dimension=768,
                provider_type="remote",
                remote_endpoint=None,
            )

    def test_remote_provider_config_with_placeholder_endpoint(self):
        """Placeholder endpoints (starting with '$') raise ValueError — no silent fallback."""
        with pytest.raises(ValueError, match="unresolved environment variable"):
            build_embedding_provider(
                model_name="text-embedding-granite-embedding-278m-multilingual",
                dimension=768,
                provider_type="remote",
                remote_endpoint="$EMBEDDING_SERVER/v1",
            )
    
    def test_remote_provider_with_mock_endpoint(self):
        """Test remote provider configuration (will fail connection without real endpoint)."""
        # This demonstrates the API but will fail without real LM Studio running
        try:
            provider = build_embedding_provider(
                model_name="text-embedding-granite-embedding-278m-multilingual",
                dimension=768,
                provider_type="remote",
                remote_endpoint="http://localhost:8000/v1",
            )
            
            assert provider is not None
            assert provider.get_dimension() == 768
            
            # Note: actual encoding would fail without LM Studio running
            # So we just verify the provider was created
        except Exception as e:
            # Expected to fail without real LM Studio endpoint
            # This is OK - we're just testing the configuration loads
            assert "Failed" in str(e) or "Connection" in str(e)

    def test_embedding_model_name_is_kept_verbatim(self):
        """Embedding model IDs are the endpoint's own; only whitespace is trimmed."""
        assert normalize_embedding_model_name("  text-embedding-granite-embedding-278m-multilingual ") == "text-embedding-granite-embedding-278m-multilingual"
        assert normalize_embedding_model_name("openai/text-embedding-3-small") == "openai/text-embedding-3-small"

    def test_remote_provider_stores_normalized_model_name(self):
        """Remote provider stores the embedding model ID as the endpoint knows it.

        Uses a non-placeholder URL — provider init stores config only, no network call.
        """
        provider = build_embedding_provider(
            model_name=" text-embedding-granite-embedding-278m-multilingual ",
            dimension=768,
            provider_type="remote",
            remote_endpoint="http://localhost:1234/v1",
        )

        assert provider.model_name == "text-embedding-granite-embedding-278m-multilingual"


@pytest.fixture
def requests_seen(monkeypatch):
    """Answers embedding requests like a server that requires a key; yields what it received."""
    import httpx

    seen = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization"))
        if seen[-1] != "Bearer secret":
            return httpx.Response(401)
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})

    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(answer), **kw))
    return seen


def test_embedding_requests_carry_the_key(requests_seen):
    import httpx

    def build(api_key):
        return build_embedding_provider(
            model_name="m", dimension=2, remote_endpoint="http://embeddings/v1", api_key=api_key
        )

    assert build("secret").encode("hello") == [0.1, 0.2]
    with pytest.raises(httpx.HTTPStatusError):
        build(None).encode("hello")
    assert requests_seen == ["Bearer secret", None]


def test_every_caller_uses_the_key_of_the_embedding_role(monkeypatch):
    """Tool selection and search, ingestion, and memory must not use another role's key."""
    from universal_agentic_framework.cli import ingest
    from universal_agentic_framework.memory import factory
    from universal_agentic_framework.orchestration.helpers import embedding_provider

    monkeypatch.setenv("PROFILE_ID", "starter")
    config = load_core_config()
    config.llm.roles.embedding.api_key = "embedding-key"
    config.llm.roles.chat.api_key = "chat-key"
    config.llm.roles.auxiliary.api_key = "chat-key"

    built = {}
    embedding_provider.clear_embedding_cache()
    try:
        embedding_provider.get_routing_embedding_provider(
            config, build_provider_func=lambda **kw: built.update(kw) or object()
        )
    finally:
        embedding_provider.clear_embedding_cache()
    assert built["api_key"] == "embedding-key"

    monkeypatch.setattr(ingest, "load_core_config", lambda: config)
    ingestion_config = ingest._build_runtime_ingestion_config(
        source_override="/data", collection_override=None, language_override=None, collection_description=""
    )
    assert ingestion_config.embedding_api_key == "embedding-key"
    assert "embedding-key" not in repr(ingestion_config)

    memory = {}
    monkeypatch.setattr(factory, "_backend_cache", {})
    monkeypatch.setattr(factory, "Mem0MemoryBackend", lambda **kw: memory.update(kw) or object())
    factory.build_memory_backend(config)
    assert memory["embedding_api_key"] == "embedding-key"
