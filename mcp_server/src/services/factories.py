"""Factory classes for creating LLM, Embedder, and Database clients."""

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.embedder import EmbedderClient, OpenAIEmbedder
from graphiti_core.llm_client import LLMClient, OpenAIClient
from graphiti_core.llm_client.config import LLMConfig as GraphitiLLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient

from config.schema import DatabaseConfig, EmbedderConfig, LLMConfig

# Try to import FalkorDriver if available
try:
    from graphiti_core.driver.falkordb_driver import FalkorDriver  # noqa: F401

    HAS_FALKOR = True
except ImportError:
    HAS_FALKOR = False

def _validate_api_key(provider_name: str, api_key: str | None, logger) -> str:
    """Validate API key is present.

    Args:
        provider_name: Name of the provider (e.g., 'OpenAI')
        api_key: The API key to validate
        logger: Logger instance for output

    Returns:
        The validated API key

    Raises:
        ValueError: If API key is None or empty
    """
    if not api_key:
        raise ValueError(
            f'{provider_name} API key is not configured. Please set the appropriate environment variable.'
        )

    logger.info(f'Creating {provider_name} client')

    return api_key


def is_non_openai_provider(base_url: str | None) -> bool:
    """
    Detect if the base_url points to a non-OpenAI provider.

    Returns True if base_url is set and doesn't point to OpenAI's official API.
    This includes Ollama, LM Studio, vLLM, and other OpenAI-compatible providers.
    """
    if not base_url:
        return False

    # OpenAI's official endpoints
    openai_domains = ['api.openai.com']

    # Check if base_url contains any official OpenAI domain
    return not any(domain in base_url for domain in openai_domains)


def reasoning_effort_for_model(model: str) -> str | None:
    """Reasoning effort to send for a reasoning model, or None if not one.

    Reasoning models (o1, o3, gpt-5 family) need an effort; non-reasoning models
    must not receive one. gpt-5.5 runs with reasoning off ('none') for lower
    cost/latency (comparable extraction quality); earlier reasoning models keep
    the cheapest broadly-supported tier ('minimal').
    """
    if not model.startswith(('o1', 'o3', 'gpt-5')):
        return None
    return 'none' if model.startswith('gpt-5.5') else 'minimal'


class LLMClientFactory:
    """Factory for creating LLM clients based on configuration."""

    @staticmethod
    def create(config: LLMConfig) -> LLMClient:
        """Create an LLM client based on the configured provider."""
        import logging

        logger = logging.getLogger(__name__)

        provider = config.provider.lower()

        match provider:
            case 'openai':
                if not config.providers.openai:
                    raise ValueError('OpenAI provider configuration not found')

                api_key = config.providers.openai.api_key
                _validate_api_key('OpenAI', api_key, logger)

                from graphiti_core.llm_client.config import LLMConfig as CoreLLMConfig

                # Use the same model for both main and small model slots
                small_model = config.model

                llm_config = CoreLLMConfig(
                    api_key=api_key,
                    model=config.model,
                    small_model=small_model,
                    # None is intentional for reasoning models; core LLMConfig stores it
                    # verbatim and downstream clients omit temperature when it is None.
                    temperature=config.temperature,  # type: ignore[arg-type]
                    max_tokens=config.max_tokens,
                    base_url=config.providers.openai.api_url,
                )

                # Detect if we're using a non-OpenAI provider (Ollama, LM Studio, etc)
                use_generic_client = is_non_openai_provider(config.providers.openai.api_url)

                if use_generic_client:
                    # Use OpenAIGenericClient for Ollama and other OpenAI-compatible providers
                    # This uses the standard Chat Completions API instead of Responses API
                    return OpenAIGenericClient(
                        config=llm_config,
                        max_tokens=config.max_tokens,
                        structured_output_mode=config.structured_output_mode,
                    )
                else:
                    # Use OpenAIClient for official OpenAI API (supports Responses API).
                    # Reasoning models get a reasoning effort; others must not.
                    effort = reasoning_effort_for_model(config.model)
                    if effort is not None:
                        return OpenAIClient(config=llm_config, reasoning=effort, verbosity='low')
                    return OpenAIClient(config=llm_config)

            case _:
                raise ValueError(f'Unsupported LLM provider: {provider}')


class EmbedderFactory:
    """Factory for creating Embedder clients based on configuration."""

    @staticmethod
    def create(config: EmbedderConfig) -> EmbedderClient:
        """Create an Embedder client based on the configured provider."""
        import logging

        logger = logging.getLogger(__name__)

        provider = config.provider.lower()

        match provider:
            case 'openai':
                if not config.providers.openai:
                    raise ValueError('OpenAI provider configuration not found')

                api_key = config.providers.openai.api_key
                _validate_api_key('OpenAI Embedder', api_key, logger)

                from graphiti_core.embedder.openai import OpenAIEmbedderConfig

                embedder_config = OpenAIEmbedderConfig(
                    api_key=api_key,
                    embedding_model=config.model,
                    base_url=config.providers.openai.api_url,  # Support custom endpoints like Ollama
                    embedding_dim=config.dimensions,  # Support custom embedding dimensions
                )
                return OpenAIEmbedder(config=embedder_config)

            case _:
                raise ValueError(f'Unsupported Embedder provider: {provider}')


class CrossEncoderFactory:
    """Factory for creating cross-encoder (reranker) clients based on configuration.

    Graphiti defaults the cross_encoder to OpenAIRerankerClient, which needs an OpenAI API key.
    To keep the server usable on non-OpenAI setups, pick a reranker from the LLM provider, then
    the embedder provider, and fall back to the local BGE reranker.
    """

    @staticmethod
    def create(llm_config: LLMConfig, embedder_config: EmbedderConfig) -> CrossEncoderClient:
        """Create a cross-encoder client based on the configured providers."""
        import logging

        logger = logging.getLogger(__name__)

        # Try the LLM provider first, then the embedder, before falling back to a local model.
        for source, config in (('LLM', llm_config), ('embedder', embedder_config)):
            reranker = CrossEncoderFactory._reranker_for_provider(source, config, logger)
            if reranker is not None:
                return reranker

        # No provider reranker available, so use the
        # local BGE cross-encoder, which needs no API key.
        logger.warning(
            'No provider reranker available, using local BGERerankerClient '
            '(downloads BAAI/bge-reranker-v2-m3, ~2.3 GB, on first run)'
        )
        try:
            from graphiti_core.cross_encoder.bge_reranker_client import BGERerankerClient
        except ImportError as e:
            raise ValueError(
                'No provider reranker is available for this configuration, and the local '
                'BGE fallback requires the optional sentence-transformers dependency. '
                "Install the MCP server's 'providers' extra (uv sync --extra providers), "
                "install graphiti-core's 'sentence-transformers' extra "
                "(pip install 'graphiti-core[sentence-transformers]'), or configure the "
                'LLM or embedder provider as OpenAI with a valid API key.'
            ) from e

        return BGERerankerClient()

    @staticmethod
    def _reranker_for_provider(
        source: str, config: LLMConfig | EmbedderConfig, logger
    ) -> CrossEncoderClient | None:
        """Return a reranker for this provider, or None if it has no native one."""
        provider = config.provider.lower()

        match provider:
            case 'openai':
                if not config.providers.openai:
                    return None
                from graphiti_core.cross_encoder.openai_reranker_client import (
                    OpenAIRerankerClient,
                )

                logger.info(f'Using OpenAIRerankerClient from {source} provider')
                return OpenAIRerankerClient(
                    config=GraphitiLLMConfig(
                        api_key=config.providers.openai.api_key,
                        base_url=config.providers.openai.api_url,
                    )
                )

            case _:
                return None


class DatabaseDriverFactory:
    """Factory for creating Database drivers based on configuration.

    Note: This returns configuration dictionaries that can be passed to Graphiti(),
    not driver instances directly, as the drivers require complex initialization.
    """

    @staticmethod
    def create_config(config: DatabaseConfig) -> dict:
        """Create database configuration dictionary based on the configured provider."""
        provider = config.provider.lower()

        match provider:
            case 'neo4j':
                # Use Neo4j config if provided, otherwise use defaults
                if config.providers.neo4j:
                    neo4j_config = config.providers.neo4j
                else:
                    # Create default Neo4j configuration
                    from config.schema import Neo4jProviderConfig

                    neo4j_config = Neo4jProviderConfig()

                # Check for environment variable overrides (for CI/CD compatibility)
                import os

                uri = os.environ.get('NEO4J_URI', neo4j_config.uri)
                username = os.environ.get('NEO4J_USER', neo4j_config.username)
                password = os.environ.get('NEO4J_PASSWORD', neo4j_config.password)

                return {
                    'uri': uri,
                    'user': username,
                    'password': password,
                    # Note: database and use_parallel_runtime would need to be passed
                    # to the driver after initialization if supported
                }

            case 'falkordb':
                if not HAS_FALKOR:
                    raise ValueError(
                        'FalkorDB driver not available in current graphiti-core version'
                    )

                # Use FalkorDB config if provided, otherwise use defaults
                if config.providers.falkordb:
                    falkor_config = config.providers.falkordb
                else:
                    # Create default FalkorDB configuration
                    from config.schema import FalkorDBProviderConfig

                    falkor_config = FalkorDBProviderConfig()

                # Check for environment variable overrides (for CI/CD compatibility)
                import os
                from urllib.parse import urlparse

                uri = os.environ.get('FALKORDB_URI', falkor_config.uri)
                username = os.environ.get('FALKORDB_USERNAME')
                password = os.environ.get('FALKORDB_PASSWORD', falkor_config.password)
                database = os.environ.get('FALKORDB_DATABASE', falkor_config.database)

                # Parse the URI to extract host and port
                parsed = urlparse(uri)
                host = parsed.hostname or 'localhost'
                port = parsed.port or 6379
                username = username or parsed.username or falkor_config.username

                return {
                    'driver': 'falkordb',
                    'host': host,
                    'port': port,
                    'username': username,
                    'password': password,
                    'database': database,
                }

            case _:
                raise ValueError(f'Unsupported Database provider: {provider}')
