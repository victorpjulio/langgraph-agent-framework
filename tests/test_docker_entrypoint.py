"""docker-entrypoint.sh decides which DNS servers a container uses. A wrong choice is invisible until a hostname lookup fails:
the first version hardcoded a public resolver and broke on a network that blocks public DNS; the second ran `ip route`, which the
republished base image does not have, so it silently fell back to the same public resolver and failed the same way. So the real
script is run with the kernel's route-table format, a temporary resolv.conf, and an EMPTY PATH (no `ip`, no awk, nothing but shell
builtins), which is what makes "works in the image" a property of the test and not a hope."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "docker-entrypoint.sh"
TRUE = shutil.which("true")
SH = shutil.which("sh")

HEADER = "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n"


def route(dest: str, gateway: str, mask: str = "00000000") -> str:
    return f"eth0\t{dest}\t{gateway}\t0003\t0\t0\t0\t{mask}\t0\t0\t0\n"


def _run(tmp_path: Path, *, table: str | None, dns_servers: str | None = None, command=None):
    """Runs the entrypoint. `table` is the content of /proc/net/route (None: the file does not exist)."""
    table_path = tmp_path / "route"
    if table is not None:
        table_path.write_text(table)
    resolv = tmp_path / "resolv.conf"
    resolv.write_text("nameserver 192.168.64.5\n")  # what the runtime mounts: the dead relay
    env = {"PATH": "/nonexistent", "RESOLV_CONF": str(resolv), "ROUTE_TABLE": str(table_path)}
    if dns_servers is not None:
        env["DNS_SERVERS"] = dns_servers
    done = subprocess.run([SH, str(SCRIPT), *(command or [TRUE])], env=env, capture_output=True, text=True)
    return done, resolv.read_text()


def servers(text: str) -> list[str]:
    return [line.split()[1] for line in text.splitlines() if line.startswith("nameserver")]


def test_the_default_gateway_is_read_from_the_route_table_and_comes_first(tmp_path):
    # 0140A8C0 is 192.168.64.1 as the kernel prints it (byte-reversed); the second line is the on-link subnet, not a default route
    table = HEADER + route("00000000", "0140A8C0") + route("0040A8C0", "00000000", "00FFFFFF")
    done, text = _run(tmp_path, table=table)
    assert done.returncode == 0
    assert servers(text) == ["192.168.64.1", "1.1.1.1"]
    assert "options timeout:2 attempts:2" in text  # a dead first server must not stall every lookup for the default 5s x 2
    assert "192.168.64.5" not in text  # the dead relay is gone


def test_other_gateways_decode_correctly(tmp_path):
    # 10.1.2.254 = 0A 01 02 FE -> FE02010A ; 172.16.0.1 = AC 10 00 01 -> 010010AC
    assert servers(_run(tmp_path, table=HEADER + route("00000000", "FE02010A"))[1])[0] == "10.1.2.254"
    assert servers(_run(tmp_path, table=HEADER + route("00000000", "010010AC"))[1])[0] == "172.16.0.1"


def test_it_works_with_nothing_on_the_path_at_all(tmp_path):
    """The whole point of the route-table version: no ip, no awk, no sed, only shell builtins."""
    done, text = _run(tmp_path, table=HEADER + route("00000000", "0140A8C0"))
    assert done.returncode == 0 and servers(text)[0] == "192.168.64.1"


def test_an_explicit_dns_servers_setting_wins_over_the_gateway(tmp_path):
    _, text = _run(tmp_path, table=HEADER + route("00000000", "0140A8C0"), dns_servers="10.0.0.2 10.0.0.3")
    assert servers(text) == ["10.0.0.2", "10.0.0.3"]


def test_a_default_route_with_no_gateway_is_not_turned_into_a_server(tmp_path):
    """Gateway 00000000 is an on-link default route: there is no gateway to ask."""
    assert servers(_run(tmp_path, table=HEADER + route("00000000", "00000000"))[1]) == ["1.1.1.1"]


def test_no_default_route_still_writes_a_working_fallback(tmp_path):
    assert servers(_run(tmp_path, table=HEADER + route("0040A8C0", "00000000", "00FFFFFF"))[1]) == ["1.1.1.1"]


def test_a_missing_or_garbled_route_table_still_writes_a_working_fallback(tmp_path):
    assert servers(_run(tmp_path, table=None)[1]) == ["1.1.1.1"]
    assert servers(_run(tmp_path, table="not a route table\n00000000 zz\n")[1]) == ["1.1.1.1"]
    assert servers(_run(tmp_path, table=HEADER + route("00000000", "0140A8"))[1]) == ["1.1.1.1"]  # too short to be an address


def test_the_real_command_is_exec_d_with_its_arguments_and_exit_status(tmp_path):
    done, _ = _run(tmp_path, table=HEADER + route("00000000", "0140A8C0"), command=[SH, "-c", "echo hello $0; exit 7"])
    assert done.returncode == 7 and done.stdout.strip() == f"hello {SH}"


def test_the_route_table_as_a_vessel_container_actually_prints_it(tmp_path):
    """Pasted from `vessel exec opie-agent cat /proc/net/route` (2026-10-02): spaces, not tabs, and trailing padding."""
    real = (
        "Iface   Destination     Gateway         Flags   RefCnt  Use     Metric  Mask            MTU  Window   IRTT          \n"
        "eth0    00000000        0140A8C0        0003    0       0       0       00000000        0    00                    \n"
        "eth0    0040A8C0        00000000        0001    0       0       0       00FFFFFF        0    00\n"
    )
    assert servers(_run(tmp_path, table=real)[1]) == ["192.168.64.1", "1.1.1.1"]
