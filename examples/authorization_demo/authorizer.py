"""A real Authorizer implementation for examples/agents/authorization-demo/
config.yaml (§15) — deliberately simple ownership semantics, not a
production access-control system: notebook "nb-1" is owned by "alice".

Lives here, outside the agent's own directory, because config.authorizer is
a dotted-ref *Python import* (unlike a colocated tools.py, which is loaded
by file path) — "authorization-demo" has a hyphen, so no dotted path can
ever reach anything inside it. See docs/design.md §15 for the same note in
context.
"""

from framework.authorization import AuthorizationDecision, ResourceVerification

_OWNERS = {"nb-1": "alice"}


class NotebookAuthorizer:
    fail_open_on_unavailable = False

    def check(self, identity, workspace, resource_type, resource_id, action) -> AuthorizationDecision:
        if resource_id is None:
            # Workspace-level check (list/create) — allowed for everyone in
            # this simple demo; a real Authorizer would check a role here too.
            return AuthorizationDecision(allow=True, resource_verification=ResourceVerification.SKIPPED)

        owner = _OWNERS.get(resource_id)
        if owner is None:
            return AuthorizationDecision(
                allow=False,
                resource_verification=ResourceVerification.NOT_VERIFIED,
                reason=f"no such {resource_type} {resource_id!r}",
            )
        if action == "viewer":
            return AuthorizationDecision(allow=True, resource_verification=ResourceVerification.VERIFIED)
        if identity.subject == owner:
            return AuthorizationDecision(allow=True, resource_verification=ResourceVerification.VERIFIED)
        return AuthorizationDecision(
            allow=False,
            resource_verification=ResourceVerification.VERIFIED,
            reason=f"{identity.subject!r} is not the owner of {resource_id!r} (owner: {owner!r})",
        )


NOTEBOOK_AUTHORIZER = NotebookAuthorizer()
