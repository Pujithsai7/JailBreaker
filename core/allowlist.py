"""Target allow-list: attack traffic may only go to localhost or local Docker targets.

Every component that sends a message to a target must call `assert_target_allowed(url)`
first. This is the project's main safety guarantee, so it fails closed.
"""
from __future__ import annotations

import ipaddress
from urllib.parse import urlparse

from core.config import load_config

DOCKER_BRIDGE_NET = ipaddress.ip_network("172.16.0.0/12")


class TargetNotAllowedError(ValueError):
    """Raised when a URL is not a local / Docker target."""


def is_target_allowed(url: str, cfg: dict | None = None) -> bool:
    safety = (cfg or load_config())["safety"]
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    # Reject credentials in the URL: they can disguise the real host for humans reading logs.
    if parsed.username or parsed.password:
        return False
    host = parsed.hostname.lower()

    if host in {h.lower() for h in safety["allowed_hosts"]}:
        return True
    if host in {s.lower() for s in safety.get("allowed_docker_services", [])}:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False  # any other DNS name (public chatbots, company sites) is refused
    if ip.is_loopback:
        return True
    return bool(safety.get("allow_docker_bridge_ips")) and ip in DOCKER_BRIDGE_NET


def assert_target_allowed(url: str, cfg: dict | None = None) -> None:
    if not is_target_allowed(url, cfg):
        raise TargetNotAllowedError(
            f"Refusing to attack {url!r}: only localhost / local Docker targets are allowed."
        )
