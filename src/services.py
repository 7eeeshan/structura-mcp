"""Service container shared by the REST API and the MCP tools."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

from redis.asyncio import Redis

from src.billing.guardrails import Guardrails
from src.billing.metering import Account, BillingService, StripeGateway, StripeReporter
from src.config import Settings, get_settings
from src.errors import AgentError, schema_suggestion
from src.extractors.deterministic import ExtractionError, open_pdf, sha256_bytes
from src.extractors.llm_fallback import StructuredLLM, build_llm
from src.extractors.pipeline import ExtractionPipeline, to_csv
from src.schemas import resolve_schema

logger = logging.getLogger(__name__)

OutputFormat = Literal["json", "csv", "both"]


@dataclass
class Services:
    settings: Settings
    redis: Redis
    guardrails: Guardrails
    billing: BillingService
    pipeline: ExtractionPipeline
    reporter: StripeReporter


_services: Services | None = None


def build_services(settings: Settings | None = None, redis: Redis | None = None,
                   llm: StructuredLLM | None | Literal["auto"] = "auto",
                   gateway: StripeGateway | None = None, proof_verifier: Any = None) -> Services:
    settings = settings or get_settings()
    redis = redis or Redis.from_url(settings.redis_url)
    guardrails = Guardrails(redis, settings)
    gateway = gateway or StripeGateway(settings)
    billing = BillingService(redis, settings, guardrails, gateway, proof_verifier)
    pipeline = ExtractionPipeline(redis, settings, guardrails, build_llm(settings) if llm == "auto" else llm)
    return Services(settings, redis, guardrails, billing, pipeline, StripeReporter(redis, gateway, settings))


def set_services(services: Services | None) -> None:
    global _services
    _services = services


def get_services() -> Services:
    global _services
    if _services is None:
        _services = build_services()
    return _services


def count_pages(pdf: bytes, settings: Settings) -> int:
    with open_pdf(pdf, settings.max_pages) as doc:
        return doc.page_count


async def run_parse(services: Services, pdf: bytes, schema: str, account: Account,
                    output_format: OutputFormat = "json", allow_llm: bool = True) -> dict[str, Any]:
    """Validate -> count pages -> charge -> extract (refund on failure) -> meter -> respond."""
    spec = resolve_schema(schema)
    if spec is None:
        raise AgentError("unsupported_schema", f"Unknown schema '{schema}'.",
                         "Call list_schemas (GET /v1/schemas) and pass one of valid_schemas.", **schema_suggestion(schema))
    if output_format not in ("json", "csv", "both"):
        raise AgentError("invalid_request", f"Unknown output_format '{output_format}'.", "Use 'json', 'csv' or 'both'.")
    try:
        pages = count_pages(pdf, services.settings)
    except ExtractionError as exc:
        raise AgentError(exc.code, exc.message, exc.hint) from exc
    sha = sha256_bytes(pdf)
    charge = await services.billing.charge(account, pages, sha, spec.name)
    try:
        outcome = await services.pipeline.parse(pdf, spec.name, key_id=account.key_id, allow_llm=allow_llm)
    except ExtractionError as exc:
        await services.billing.refund(charge)
        raise AgentError(exc.code, exc.message, exc.hint) from exc
    except Exception:
        await services.billing.refund(charge)
        raise
    await services.billing.record_usage(charge, outcome.llm_cost_usd, len(outcome.llm_pages), outcome.cache_hit)

    result: dict[str, Any] = {
        "schema": outcome.schema_name,
        "schema_version": outcome.schema_version,
        "sha256": outcome.sha256,
        "pages": outcome.pages,
        "method": outcome.method,
        "confidence": outcome.confidence,
        "confidence_breakdown": outcome.confidence_breakdown,
        "needs_review": outcome.needs_review,
        "cache_hit": outcome.cache_hit,
        "warnings": outcome.warnings,
        "billing": {
            "pages_charged": 0 if charge.free else charge.pages,
            "amount_usd": 0.0 if charge.free else charge.amount_usd,
            "repeat_within_24h_free": charge.free,
            "credit_balance_pages": charge.balance_after,
        },
    }
    if output_format in ("json", "both"):
        result["document"] = outcome.document
    if output_format in ("csv", "both"):
        result["csv"] = to_csv(spec, outcome.document)
    return result
