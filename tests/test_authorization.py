"""Unit tests for framework/authorization.py (§15): the pure Authorizer
protocol/decision types, the allow/deny composition rule, and dotted-ref
loading. The authorize graph node itself is tested through a real compiled
graph in test_graph_compiler.py — this file is the logic underneath that."""

import pytest

from framework.authorization import (
    AuthorizationDecision,
    Identity,
    ResourceVerification,
    decision_permits,
    load_authorizer,
)


class _FakeAuthorizer:
    def __init__(self, fail_open_on_unavailable: bool) -> None:
        self.fail_open_on_unavailable = fail_open_on_unavailable

    def check(self, identity, workspace, resource_type, resource_id, action):
        raise NotImplementedError  # not exercised by these tests


def test_decision_permits_when_allow_and_verified():
    authorizer = _FakeAuthorizer(fail_open_on_unavailable=False)
    decision = AuthorizationDecision(allow=True, resource_verification=ResourceVerification.VERIFIED)
    assert decision_permits(decision, authorizer) is True


def test_decision_denies_when_allow_is_false_regardless_of_verification():
    authorizer = _FakeAuthorizer(fail_open_on_unavailable=True)
    decision = AuthorizationDecision(allow=False, resource_verification=ResourceVerification.VERIFIED)
    assert decision_permits(decision, authorizer) is False


def test_decision_denies_on_not_verified_even_if_allow_is_true():
    """The role check and the ownership/topology check combine — a role
    allow doesn't override a resource that's confirmed not to belong to
    this workspace."""
    authorizer = _FakeAuthorizer(fail_open_on_unavailable=True)
    decision = AuthorizationDecision(allow=True, resource_verification=ResourceVerification.NOT_VERIFIED)
    assert decision_permits(decision, authorizer) is False


def test_decision_permits_on_skipped():
    authorizer = _FakeAuthorizer(fail_open_on_unavailable=False)
    decision = AuthorizationDecision(allow=True, resource_verification=ResourceVerification.SKIPPED)
    assert decision_permits(decision, authorizer) is True


def test_decision_on_unavailable_defers_to_authorizer_fail_open_policy():
    decision = AuthorizationDecision(allow=True, resource_verification=ResourceVerification.UNAVAILABLE)
    assert decision_permits(decision, _FakeAuthorizer(fail_open_on_unavailable=True)) is True
    assert decision_permits(decision, _FakeAuthorizer(fail_open_on_unavailable=False)) is False


def test_load_authorizer_resolves_a_real_module_attribute():
    import framework.authorization as authorization_module

    authorization_module._test_sentinel_authorizer = _FakeAuthorizer(fail_open_on_unavailable=False)
    try:
        loaded = load_authorizer("framework.authorization:_test_sentinel_authorizer")
        assert loaded is authorization_module._test_sentinel_authorizer
    finally:
        del authorization_module._test_sentinel_authorizer


def test_load_authorizer_rejects_a_ref_with_no_colon():
    with pytest.raises(ValueError, match="module.path:attribute_name"):
        load_authorizer("no_colon_here")


def test_load_authorizer_raises_on_unknown_attribute():
    with pytest.raises(AttributeError, match="nonexistent_attribute"):
        load_authorizer("framework.authorization:nonexistent_attribute")


def test_identity_carries_opaque_subject_and_claims():
    identity = Identity(subject="user-123", claims={"email": "user@example.com"})
    assert identity.subject == "user-123"
    assert identity.claims == {"email": "user@example.com"}
