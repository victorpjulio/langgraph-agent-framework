"""docker-entrypoint.sh decides which DNS servers a container uses. A wrong choice is invisible until a hostname lookup fails
(the first version hardcoded a public resolver and broke on a network that blocks public DNS), so the choice is tested: the
real script, run with a stub `ip`, a temporary resolv.conf and a trivial command to exec."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "docker-entrypoint.sh"


def _run(tmp_path: Path, *, route: str | None, dns_servers: str | None = None, command=("true",)):
    """Runs the entrypoint. `route` is what the stub `ip route` prints (None: no `ip` command at all)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    if route is not None:
        stub = bin_dir / "ip"
        stub.write_text(f"#!/bin/sh\nprintf '%s\\n' {route!r}\n")
        stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    resolv = tmp_path / "resolv.conf"
    resolv.write_text("nameserver 192.168.64.5\n")  # what the runtime mounts: the dead relay
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "RESOLV_CONF": str(resolv)}
    if dns_servers is not None:
        env["DNS_SERVERS"] = dns_servers
    done = subprocess.run(["sh", str(SCRIPT), *command], env=env, capture_output=True, text=True)
    return done, resolv.read_text()


def test_the_default_gateway_is_first_and_the_public_resolver_is_only_a_fallback(tmp_path):
    done, text = _run(tmp_path, route="default via 192.168.64.1 dev eth0\n192.168.64.0/24 dev eth0 scope link")
    assert done.returncode == 0
    assert text.splitlines()[:2] == ["nameserver 192.168.64.1", "nameserver 1.1.1.1"]
    assert "options timeout:2 attempts:2" in text  # a dead first server must not stall every lookup for the default 5s x 2
    assert "192.168.64.5" not in text  # the dead relay is gone


def test_an_explicit_dns_servers_setting_wins_over_the_gateway(tmp_path):
    _, text = _run(tmp_path, route="default via 192.168.64.1 dev eth0", dns_servers="10.0.0.2 10.0.0.3")
    assert [l for l in text.splitlines() if l.startswith("nameserver")] == ["nameserver 10.0.0.2", "nameserver 10.0.0.3"]


def test_without_a_default_route_it_still_writes_a_working_fallback(tmp_path):
    _, text = _run(tmp_path, route="192.168.64.0/24 dev eth0 scope link")
    assert [l for l in text.splitlines() if l.startswith("nameserver")] == ["nameserver 1.1.1.1"]


def test_without_the_ip_command_it_still_writes_a_working_fallback(tmp_path):
    _, text = _run(tmp_path, route=None)
    assert [l for l in text.splitlines() if l.startswith("nameserver")] == ["nameserver 1.1.1.1"]


def test_the_real_command_is_exec_d_with_its_arguments_and_exit_status(tmp_path):
    done, _ = _run(tmp_path, route="default via 192.168.64.1 dev eth0", command=("sh", "-c", "echo hello $0; exit 7"))
    assert done.returncode == 7 and done.stdout.strip() == "hello sh"


def test_a_default_route_with_no_gateway_does_not_turn_a_keyword_into_a_nameserver(tmp_path):
    """`default dev eth0 scope link` has no `via`: the third word is 'scope', which must never be written as a server."""
    _, text = _run(tmp_path, route="default dev eth0 scope link")
    assert [l for l in text.splitlines() if l.startswith("nameserver")] == ["nameserver 1.1.1.1"]
