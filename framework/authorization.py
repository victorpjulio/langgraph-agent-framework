"""Resource authorization (§15, v0.6): identity propagation + a pluggable
`Authorizer`, checked per-tool, not per-agent. Distinct from §16's curated
tool access — that's a *static*, compile-time decision about which tools an
agent can have bound at all; this is a *runtime*, per-call, identity-based
decision about whether *this* subject can act on *this* resource.

Two things, not one (originally conflated as "add OPA support"):

1. Identity has nowhere to live except LangGraph's own `configurable` — it's
   not part of checkpointed state (confirmed by hand: `configurable` never
   gets replayed as conversation history), which is exactly right for "who
   is running this turn." Three keys live there: `identity` (the end user,
   used for every `Authorizer.check()` call below), `service_identity` (the
   framework's own bot identity — read directly by a tool that needs to act
   *as the service*, not on the end user's behalf; this module builds no
   machinery for it beyond the convention, since which tools need it is
   entirely tool-specific), and `workspace` (every real call is scoped to
   one — sourced from the calling context, not YAML, since a tool itself
   doesn't have one fixed workspace).
2. A pluggable `Authorizer`, called from a new `authorize` graph node
   (`framework/graph_compiler.py`) inserted only when at least one bound
   tool declares an `authorization:` block — agents with no protected tools
   get the exact same graph shape as before this existed.
"""

from __future__ import annotations

import importlib
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from framework.config_schema import AuthorizationConfig


class Identity(BaseModel):
    subject: str
    claims: dict[str, Any] = Field(default_factory=dict)


class ResourceVerification(str, Enum):
    VERIFIED = "verified"
    NOT_VERIFIED = "not_verified"
    SKIPPED = "skipped"
    UNAVAILABLE = "unavailable"


class AuthorizationDecision(BaseModel):
    allow: bool
    resource_verification: ResourceVerification
    reason: str | None = None


class Authorizer(Protocol):
    """`fail_open_on_unavailable` is a required attribute, not an optional
    one with a quiet default — fail-open vs. fail-closed when the topology
    system is down is a decision for whoever configures the `Authorizer`,
    never one this framework should pick silently on their behalf."""

    fail_open_on_unavailable: bool

    def check(
        self,
        identity: Identity,
        workspace: str,
        resource_type: str,
        resource_id: str | None,
        action: str,
    ) -> AuthorizationDecision: ...


def decision_permits(decision: AuthorizationDecision, authorizer: Authorizer) -> bool:
    """The role check (`allow`) and the ownership/topology check
    (`resource_verification`) combine: `allow=False` is an unconditional
    deny regardless of verification; `NOT_VERIFIED` is always a deny even if
    `allow=True` (the resource doesn't belong to this workspace at all —
    404-worthy, not 403-worthy, but still not proceed-worthy); `SKIPPED`
    never gates anything on its own; `UNAVAILABLE` defers to the
    `Authorizer`'s own configured policy rather than a default this
    framework picks."""
    if not decision.allow:
        return False
    if decision.resource_verification == ResourceVerification.NOT_VERIFIED:
        return False
    if decision.resource_verification == ResourceVerification.UNAVAILABLE:
        return authorizer.fail_open_on_unavailable
    return True  # VERIFIED or SKIPPED


def load_authorizer(dotted_ref: str) -> Authorizer:
    """`dotted_ref` is `"module.path:attribute_name"` — same "dotted path,
    not a plain import" shape as `--tools-module`'s own dotted-module
    convention, one level more specific since this names a single attribute
    (an already-constructed `Authorizer` instance) rather than a module
    exposing a list."""
    module_path, _, attribute_name = dotted_ref.partition(":")
    if not module_path or not attribute_name:
        raise ValueError(
            f"authorizer {dotted_ref!r} must be 'module.path:attribute_name' — "
            "got no ':' separator or an empty side"
        )
    module = importlib.import_module(module_path)
    try:
        return getattr(module, attribute_name)
    except AttributeError:
        raise AttributeError(
            f"module {module_path!r} has no attribute {attribute_name!r} "
            f"(authorizer={dotted_ref!r})"
        ) from None


def decode_jwt_claims(
    token: str,
    *,
    issuer: str,
    audience: str,
    jwks_client: Any,
) -> Identity | None:
    """Decode and validate a JWT, returning an `Identity` with the extracted
    `sub` (subject) claim and all other claims — `None` if the token is
    invalid. The signing key is fetched from the already-configured
    `PyJWKClient` (same instance `OidcAuth` uses), so this avoids duplicate
    key-fetch overhead when the route handler also needs to verify the token.

    Called by the route handler after `_require_auth` has confirmed the token
    is valid — this is a second decode, but the signing key is cached, so the
    only cost is the JWT signature verification itself. Confirmed by hand:
    `PyJWKClient` caches signing keys by `kid`, so the JWKS fetch and key
    derivation are skipped on the second call."""
    import jwt

    try:
        signing_key = jwks_client.get_signing_key_from_jwt(token)
        payload = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256", "ES256"],
            audience=audience,
            issuer=issuer,
        )
    except jwt.PyJWTError:
        return None
    return Identity(
        subject=payload.get("sub", ""),
        claims={k: v for k, v in payload.items() if k not in ("sub", "exp", "iat", "nbf", "jti")},
    )


def _coerce_identity(raw: Any) -> Identity | None:
    if raw is None or isinstance(raw, Identity):
        return raw
    return Identity.model_validate(raw)


def build_authorize_node(authorizer: Authorizer, tool_authorizations: "dict[str, AuthorizationConfig]"):
    """The `authorize` node named in §15's design: inserted between `agent`
    and `tools` only when at least one bound tool declares `authorization:`
    (`framework/graph_compiler.py` decides that; this function just builds
    the node itself). For each pending tool call in the latest `AIMessage`:
    no `authorization:` config -> pass through unchanged; otherwise extract
    `resource_id` via `resource_id_from` (or `None` — a workspace-level
    check) and call `Authorizer.check()`. A denied call never reaches the
    real tool at all — it's dropped from the `AIMessage`'s own `tool_calls`
    (rewritten in place via `add_messages`'s id-based replace, confirmed by
    hand this doesn't duplicate the message) and a synthesized `ToolMessage`
    explaining the denial takes its place, so the agent can react without
    the real tool ever executing.

    Reads `identity`/`workspace` from `config["configurable"]` (confirmed by
    hand: LangGraph delivers `configurable` to any node accepting a second
    `config: RunnableConfig` parameter, and it's never part of checkpointed
    state) — raises loudly if either is missing while a pending call
    actually needs authorization, rather than silently treating a missing
    identity as an anonymous one."""

    def authorize_node(state: dict, config: RunnableConfig) -> dict[str, Any]:
        ai_message = state["messages"][-1]
        pending = list(ai_message.tool_calls)
        gated = [tc for tc in pending if tc["name"] in tool_authorizations]

        identity: Identity | None = None
        workspace: str | None = None
        if gated:
            configurable = (config or {}).get("configurable", {})
            identity = _coerce_identity(configurable.get("identity"))
            workspace = configurable.get("workspace")
            if identity is None or workspace is None:
                raise ValueError(
                    "a pending tool call requires authorization (§15) but "
                    "configurable is missing 'identity' and/or 'workspace' — "
                    "both must be supplied at invoke time whenever an "
                    "authorization-gated tool is bound"
                )

        allowed_calls = []
        denial_messages = []
        for tc in pending:
            auth_config = tool_authorizations.get(tc["name"])
            if auth_config is None:
                allowed_calls.append(tc)
                continue
            resource_id = (
                tc["args"].get(auth_config.resource_id_from)
                if auth_config.resource_id_from
                else None
            )
            decision = authorizer.check(
                identity, workspace, auth_config.resource_type, resource_id, auth_config.action
            )
            if decision_permits(decision, authorizer):
                allowed_calls.append(tc)
            else:
                denial_messages.append(
                    ToolMessage(
                        content=f"Access denied: {decision.reason or 'not authorized'}",
                        tool_call_id=tc["id"],
                        name=tc["name"],
                    )
                )

        rewritten_ai_message = ai_message.model_copy(update={"tool_calls": allowed_calls})
        return {"messages": [rewritten_ai_message, *denial_messages]}

    return authorize_node

