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


def _run(tmp_path: Path, *, table: str | None, dns_servers: str | None = None, command=None, extra_env: dict | None = None):
    """Runs the entrypoint. `table` is the content of /proc/net/route (None: the file does not exist).
    FIX_DNS=1 is set because this module tests the DNS behavior of the entrypoint."""
    table_path = tmp_path / "route"
    if table is not None:
        table_path.write_text(table)
    resolv = tmp_path / "resolv.conf"
    resolv.write_text("nameserver 10.0.0.5\n")  # simulated dead relay
    env = {"PATH": "/nonexistent", "RESOLV_CONF": str(resolv), "ROUTE_TABLE": str(table_path), "FIX_DNS": "1"}
    if dns_servers is not None:
        env["DNS_SERVERS"] = dns_servers
    env.update(extra_env or {})
    done = subprocess.run([SH, str(SCRIPT), *(command or [TRUE])], env=env, capture_output=True, text=True)
    return done, resolv.read_text()


def servers(text: str) -> list[str]:
    return [line.split()[1] for line in text.splitlines() if line.startswith("nameserver")]


def test_the_default_gateway_is_read_from_the_route_table_and_comes_first(tmp_path):
    # 0100000A is 10.0.0.1 (byte-reversed: 0A 00 00 01 → last→first octet)
    table = HEADER + route("00000000", "0100000A") + route("0100000A", "00000000", "00FFFFFF")
    done, text = _run(tmp_path, table=table)
    assert done.returncode == 0
    assert servers(text) == ["10.0.0.1", "1.1.1.1"]
    assert "options timeout:2 attempts:2" in text  # a dead first server must not stall every lookup for the default 5s x 2
    assert "10.0.0.5" not in text  # the dead relay is gone


def test_other_gateways_decode_correctly(tmp_path):
    # 10.1.2.254 = 0A 01 02 FE -> FE02010A ; 172.16.0.1 = AC 10 00 01 -> 010010AC
    assert servers(_run(tmp_path, table=HEADER + route("00000000", "FE02010A"))[1])[0] == "10.1.2.254"
    assert servers(_run(tmp_path, table=HEADER + route("00000000", "010010AC"))[1])[0] == "172.16.0.1"


def test_it_works_with_nothing_on_the_path_at_all(tmp_path):
    """The whole point of the route-table version: no ip, no awk, no sed, only shell builtins."""
    done, text = _run(tmp_path, table=HEADER + route("00000000", "0100000A"))
    assert done.returncode == 0 and servers(text)[0] == "10.0.0.1"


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


def test_the_route_table_as_a_container_actually_prints_it(tmp_path):
    """Pasted from a container routing table: spaces, not tabs, and trailing padding."""
    real = (
        "Iface   Destination     Gateway         Flags   RefCnt  Use     Metric  Mask            MTU  Window   IRTT          \n"
        "eth0    00000000        0100000A        0003    0       0       0       00000000        0    00                    \n"
        "eth0    0000000A        00000000        0001    0       0       0       00FFFFFF        0    00\n"
    )
    assert servers(_run(tmp_path, table=real)[1]) == ["10.0.0.1", "1.1.1.1"]


# --- bearer-token auth for a served agent ------------------------------------------------------------------------------------------
# Why: publishing the agents on all interfaces (2026-10-18) would otherwise let anything on the network ask about the user's library.

PRINTF = shutil.which("printf")
OK_TABLE = HEADER + route("00000000", "0140A8C0")


def _args_seen(tmp_path: Path, command: list[str], token: str | None) -> list[str]:
    """The arguments the entrypoint finally execs, printed one per line by printf (an absolute path: the test PATH is empty)."""
    done, _ = _run(tmp_path, table=OK_TABLE, command=[PRINTF, "%s\n", *command], extra_env={"AGENT_AUTH_TOKEN": token} if token is not None else None)
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()


def test_a_serve_command_gets_the_token_appended_once_at_the_end(tmp_path):
    out = _args_seen(tmp_path, ["langgraph-agent", "--agents-dir", "agents", "serve", "libby", "--host", "0.0.0.0", "--port", "8000"], "s3cret")
    assert out[-4:] == ["--auth", "api-key", "--auth-token", "s3cret"]
    assert out.count("--auth") == 1 and out[:-4] == ["langgraph-agent", "--agents-dir", "agents", "serve", "libby", "--host", "0.0.0.0", "--port", "8000"]


def test_without_a_token_the_command_is_unchanged(tmp_path):
    assert _args_seen(tmp_path, ["langgraph-agent", "serve", "libby"], None) == ["langgraph-agent", "serve", "libby"]


def test_an_empty_token_is_treated_as_no_token(tmp_path):
    assert _args_seen(tmp_path, ["langgraph-agent", "serve", "libby"], "") == ["langgraph-agent", "serve", "libby"]


def test_a_command_that_is_not_serve_is_left_alone_even_with_a_token(tmp_path):
    assert _args_seen(tmp_path, ["langgraph-agent", "list"], "s3cret") == ["langgraph-agent", "list"]


def test_a_token_with_spaces_and_shell_characters_stays_one_argument(tmp_path):
    out = _args_seen(tmp_path, ["langgraph-agent", "serve", "libby"], "a b $HOME `x` *")
    assert out[-1] == "a b $HOME `x` *" and out[-2] == "--auth-token"



def test_store_db_injected_into_serve_command(tmp_path):
    """STORE_DB env var is injected as --store-db into the serve command."""
    done, _ = _run(tmp_path, table=OK_TABLE, command=[PRINTF, "%s\n", "langgraph-agent", "serve", "libby"], extra_env={"STORE_DB": "postgresql://u@h/db"})
    assert done.returncode == 0
    args = done.stdout.splitlines()
    assert args[-2:] == ["--store-db", "postgresql://u@h/db"]


def test_store_index_injected_with_db(tmp_path):
    """STORE_INDEX is injected alongside STORE_DB."""
    done, _ = _run(tmp_path, table=OK_TABLE, command=[PRINTF, "%s\n", "langgraph-agent", "serve"], extra_env={"STORE_DB": "postgresql://u@h/db", "STORE_INDEX": "384"})
    assert done.returncode == 0
    args = done.stdout.splitlines()
    assert args[-4:] == ["--store-db", "postgresql://u@h/db", "--store-index", "384"]


def test_store_embed_injected_with_db(tmp_path):
    """STORE_EMBED_PROVIDER and STORE_EMBED_MODEL are injected alongside STORE_DB."""
    done, _ = _run(tmp_path, table=OK_TABLE, command=[PRINTF, "%s\n", "langgraph-agent", "serve"], extra_env={
        "STORE_DB": "postgresql://u@h/db",
        "STORE_EMBED_PROVIDER": "ollama",
        "STORE_EMBED_MODEL": "bge-small-en-v1.5",
    })
    assert done.returncode == 0
    args = done.stdout.splitlines()
    assert args[-6:] == ["--store-db", "postgresql://u@h/db", "--store-embed-provider", "ollama", "--store-embed-model", "bge-small-en-v1.5"]


def test_store_flags_ignored_when_no_serve(tmp_path):
    """STORE_DB is not injected for non-serve commands."""
    done, _ = _run(tmp_path, table=OK_TABLE, command=[PRINTF, "%s\n", "langgraph-agent", "list"], extra_env={"STORE_DB": "postgresql://u@h/db"})
    assert done.returncode == 0
    args = done.stdout.splitlines()
    assert args == ["langgraph-agent", "list"]


def test_store_flags_ignored_when_no_store_db(tmp_path):
    """No STORE_DB env var → no store flags injected."""
    done, _ = _run(tmp_path, table=OK_TABLE, command=[PRINTF, "%s\n", "langgraph-agent", "serve"])
    assert done.returncode == 0
    args = done.stdout.splitlines()
    assert args == ["langgraph-agent", "serve"]
