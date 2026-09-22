"""Real Authorizer implementations loaded via config.authorizer's dotted-ref
mechanism (§15) — not directly imported and constructed the way test code
usually would, so these need to be real, resolvable module-level instances,
not locally-defined classes a test builds inline."""

from framework.authorization import AuthorizationDecision, ResourceVerification

CALLS: list[tuple] = []  # (identity.subject, workspace, resource_type, resource_id, action)


class RecordingAuthorizer:
    def __init__(
        self,
        *,
        allow: bool,
        resource_verification: ResourceVerification = ResourceVerification.VERIFIED,
        fail_open_on_unavailable: bool = False,
        reason: str | None = None,
    ) -> None:
        self._allow = allow
        self._resource_verification = resource_verification
        self.fail_open_on_unavailable = fail_open_on_unavailable
        self._reason = reason

    def check(self, identity, workspace, resource_type, resource_id, action) -> AuthorizationDecision:
        CALLS.append((identity.subject, workspace, resource_type, resource_id, action))
        return AuthorizationDecision(
            allow=self._allow,
            resource_verification=self._resource_verification,
            reason=self._reason,
        )


ALWAYS_ALLOW = RecordingAuthorizer(allow=True)
ALWAYS_DENY = RecordingAuthorizer(allow=False, reason="not permitted")
