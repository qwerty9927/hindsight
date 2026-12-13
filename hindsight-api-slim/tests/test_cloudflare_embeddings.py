"""Cloudflare Workers AI embeddings: /accounts/{id}/ai/run/@cf/... wire format."""

import pytest
from aiohttp import web

from hindsight_api.config import clear_config_cache
from hindsight_api.engine.embeddings import CloudflareEmbeddings, create_embeddings_from_env
from tests.aiohttp_stub import stub_server


@pytest.mark.asyncio
async def test_cloudflare_embeddings_wire_format_and_batching():
    """Known model initializes without probing; encode() batches {"text": [...]} and unwraps result.data."""
    bodies: list[dict] = []

    async def handler(request: web.Request) -> web.StreamResponse:
        assert request.path == "/client/v4/accounts/acc-123/ai/run/@cf/baai/bge-small-en-v1.5"
        assert request.headers["Authorization"] == "Bearer cf-token"
        body = await request.json()
        bodies.append(body)
        data = [[float(text.split()[-1]), 0.5] for text in body["text"]]
        return web.json_response({"success": True, "result": {"shape": [len(data), 2], "data": data}})

    async with stub_server(handler) as base_url:
        emb = CloudflareEmbeddings(
            api_key="cf-token",
            account_id="acc-123",
            model="baai/bge-small-en-v1.5",
            base_url=base_url + "/client/v4",
            batch_size=2,
        )
        await emb.initialize()
        assert emb.dimension == 384
        assert bodies == []  # Known model avoids startup probe

        vectors = await emb.encode(["doc 0", "doc 1", "doc 2"])

    assert vectors == [[0.0, 0.5], [1.0, 0.5], [2.0, 0.5]]
    assert sorted(len(b["text"]) for b in bodies) == [1, 2]


@pytest.mark.asyncio
async def test_cloudflare_embeddings_probes_unknown_model_dimension():
    """Unknown model probes once on initialize() to discover vector dimension."""

    async def handler(request: web.Request) -> web.StreamResponse:
        assert request.path == "/client/v4/accounts/acc-123/ai/run/@cf/custom/embed-model"
        return web.json_response({"success": True, "result": {"shape": [1, 3], "data": [[0.1, 0.2, 0.3]]}})

    async with stub_server(handler) as base_url:
        emb = CloudflareEmbeddings(
            api_key="cf-token",
            account_id="acc-123",
            model="@cf/custom/embed-model",
            base_url=base_url + "/client/v4",
        )
        await emb.initialize()
        assert emb.dimension == 3


@pytest.mark.asyncio
async def test_cloudflare_embeddings_rejects_unsuccessful_and_misaligned():
    async def fail_handler(request: web.Request) -> web.StreamResponse:
        return web.json_response({"success": False, "errors": [{"code": 1000, "message": "bad"}]})

    async with stub_server(fail_handler) as base_url:
        emb = CloudflareEmbeddings(api_key="k", account_id="acc", base_url=base_url)
        await emb.initialize()
        with pytest.raises(RuntimeError, match="unsuccessful response"):
            await emb.encode(["hello"])

    async def misaligned_handler(request: web.Request) -> web.StreamResponse:
        return web.json_response({"success": True, "result": {"data": [[1.0]]}})

    async with stub_server(misaligned_handler) as base_url:
        emb = CloudflareEmbeddings(api_key="k", account_id="acc", base_url=base_url)
        await emb.initialize()
        with pytest.raises(RuntimeError, match="1:1 alignment"):
            await emb.encode(["a", "b"])


def test_factory_builds_cloudflare_with_fallbacks(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_LLM_PROVIDER", "mock")
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_PROVIDER", "cloudflare")
    monkeypatch.delenv("HINDSIGHT_API_EMBEDDINGS_CLOUDFLARE_API_KEY", raising=False)
    monkeypatch.delenv("HINDSIGHT_API_EMBEDDINGS_CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("HINDSIGHT_API_EMBEDDINGS_CLOUDFLARE_MODEL", raising=False)
    monkeypatch.delenv("HINDSIGHT_API_EMBEDDINGS_CLOUDFLARE_BASE_URL", raising=False)
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-fallback-token")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc-fallback")
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_CLOUDFLARE_BATCH_SIZE", "16")
    clear_config_cache()
    try:
        emb = create_embeddings_from_env()
    finally:
        clear_config_cache()
    assert isinstance(emb, CloudflareEmbeddings)
    assert emb.api_key == "cf-fallback-token"
    assert emb.account_id == "acc-fallback"
    assert emb.model == "@cf/baai/bge-small-en-v1.5"
    assert emb.batch_size == 16


def test_factory_requires_cloudflare_credentials(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_LLM_PROVIDER", "mock")
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_PROVIDER", "cloudflare")
    monkeypatch.delenv("HINDSIGHT_API_EMBEDDINGS_CLOUDFLARE_API_KEY", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.delenv("HINDSIGHT_API_EMBEDDINGS_CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    clear_config_cache()
    try:
        with pytest.raises(ValueError, match="HINDSIGHT_API_EMBEDDINGS_CLOUDFLARE_API_KEY"):
            create_embeddings_from_env()

        monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_CLOUDFLARE_API_KEY", "cf-key")
        clear_config_cache()
        with pytest.raises(ValueError, match="HINDSIGHT_API_EMBEDDINGS_CLOUDFLARE_ACCOUNT_ID"):
            create_embeddings_from_env()
    finally:
        clear_config_cache()
