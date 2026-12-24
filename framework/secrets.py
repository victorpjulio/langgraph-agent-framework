"""Secrets management (§12, v0.14+): declares, validates, and resolves agent
runtime secrets.

Phase 3 (2026-12-24+): all migrated tools use required (not optional) parameters.
The framework resolves secrets once and binds them at compile time. No
os.environ reads — not in tools, not in module-level variables.
All known tools (forgejo, gatus) are migrated — 6 tools with required params.
Requires `secrets:` in each worker config for actual binding.

Phase 2 (v0.15): `secret_binder.py` resolves secrets once and binds them into tool
arguments at compile time; tools declare dependencies via `@_bind_secrets()`
decorator; backwards compatible (unmigrated tools still read env) — NOW
deprecated: Phase 3 tools have no env fallbacks.

Phase 1 (v0.14, backwards compatible):
- `secrets:` is optional in config — if omitted, tools still read os.environ
  directly (existing behavior preserved).
- When present, validates required secrets at config-load time.
- Prevents duplicate env-name declarations (one env, many tools).
- Exposes status for diagnostic reporting (check_self).

The config declares secrets; the framework resolves them once and binds them
to tools. Phase 1 handled validation and diagnostics; Phase 2/3 wired resolved
values into tool arguments with increasing strictness.

See PROJECT.md §12 for the full design document.
"""

from __future__ import annotations

import os

from framework.config_schema import SecretsConfig


class SecretStatus:
    """One secret's resolved state: present, missing, or defaulted."""

    def __init__(self, name: str, env: str, value: str | None, is_required: bool):
        self.name = name
        self.env = env
        self.value = value
        self.is_required = is_required

    @property
    def has_value(self) -> bool:
        return self.value is not None

    @property
    def ok(self) -> bool:
        return self.has_value or not self.is_required

    def __repr__(self) -> str:
        return f"SecretStatus({self.name!r}, {'✓' if self.has_value else '✗'}, req={self.is_required})"


def resolve_secrets(secrets: list[SecretsConfig]) -> tuple[list[SecretStatus], dict[str, str]]:
    """Resolve all declared secrets. Returns (statuses, resolved_dict).

    `statuses` — one entry per declared secret, for diagnostics.
    `resolved_dict` — {secret_name: value} for binding into tools.

    Raises ValueError if a required secret is missing and has no default.
    Optional secrets with no value are excluded from the dict.
    """
    statuses: list[SecretStatus] = []
    resolved: dict[str, str] = {}

    for secret in secrets:
        value = os.environ.get(secret.env)

        if not value and secret.default is not None:
            value = secret.default

        has_value = value is not None
        statuses.append(SecretStatus(secret.name, secret.env, value, secret.required))

        if not has_value:
            if secret.required:
                raise ValueError(
                    f"secret {secret.name!r} is required (env={secret.env!r}) "
                    f"but no such environment variable is set"
                )
            # Optional + missing → skip (don't include in resolved dict)
            continue

        resolved[secret.name] = value

    return statuses, resolved


def report_secrets(secrets: list[SecretsConfig], statuses: list[SecretStatus]) -> str:
    """Return a one-line summary for diagnostic reporting (check_self output).

    Format: "Secrets: name1 ✓, name2 ✓, name3 ✗"
    """
    parts = []
    for status in statuses:
        marker = "✓" if status.has_value else "✗"
        parts.append(f"{status.name} {marker}")
    return ", ".join(parts) if parts else "(none)"
