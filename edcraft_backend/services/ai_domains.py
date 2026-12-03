"""Supported validator domains and their authoring availability."""

import os

from edcraft_validator.domains.domain_registry import available_domains

# Source commit of the validator wheel distributed with this backend.
LIBRARY_REVISION = "41a3306f5bac1f70e47af24d2342803fdf95c654"

ENABLED_DOMAINS_ENV = "AI_AUTHORING_ENABLED_DOMAINS"
DEFAULT_ENABLED_DOMAINS = ("code", "math", "chemistry", "physics")
READ_ONLY_DOMAIN_DETAIL = "This subject is no longer supported. Saved jobs are read-only."


def _supported_domains() -> tuple[str, ...]:
    # A validator wheel pinned before retirement can still register this domain.
    return tuple(name for name in available_domains() if name != "biology")


def supports_domain(name: str) -> bool:
    """Whether saved jobs may use the subject's validator at runtime."""
    return name in _supported_domains()


def enabled_domains() -> tuple[str, ...]:
    """Registered domains that are switched on, in registry order.

    A domain merged into the validator stays hidden until it is listed here, so
    re-pinning the validator cannot expose a domain before its evaluation.
    """
    raw = os.environ.get(ENABLED_DOMAINS_ENV)
    allowed = (
        DEFAULT_ENABLED_DOMAINS
        if raw is None
        else tuple(name.strip() for name in raw.split(",") if name.strip())
    )
    return tuple(name for name in _supported_domains() if name in allowed)
