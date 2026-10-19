#!/bin/sh
# vessel's own DNS relay (the address in /etc/resolv.conf on this network,
# e.g. 192.168.64.5) never actually listens (confirmed by hand, PROJECT.md
# §4) — every hostname resolution from inside a vessel container's own
# network namespace fails with "Temporary failure in name resolution",
# regardless of base image, registry, or vessel-level config. The runtime
# bind-mounts /etc/resolv.conf fresh at container *start*, not build time,
# so a Dockerfile RUN step patching it would just get silently overwritten
# the moment a real container actually starts — this has to happen here,
# in the entrypoint, immediately before the real process execs.
#
# WHICH resolver matters, and the first answer was wrong. Pointing at the
# public resolver 1.1.1.1 worked on one network and failed on another: on a
# network that only allows its own DNS, UDP/53 to 1.1.1.1 and 8.8.8.8 times
# out while TCP to the same hosts connects fine (measured from inside the
# container with scripts/dns-probe.py in platform-agent-infra). The same probe
# showed the network's internal resolvers AND the container's default gateway
# (the vessel bridge, the host) answering in ~10 ms. The gateway forwards to
# whatever DNS the host is using, so it follows the host between networks
# with nothing hardcoded; it is also the address the agents already use to
# reach the host's model server. So the order is:
#   1. $DNS_SERVERS (space separated), if set: an explicit choice wins;
#   2. the default gateway, then 1.1.1.1 as a fallback for a network where
#      the gateway does not answer DNS (each lookup then waits out one
#      timeout before the fallback is tried, hence the short timeout).
# The gateway answering DNS is one observation on one machine, not a
# documented property of vessel; if a lookup fails, run scripts/dns-probe.py
# from inside the container before changing this.
resolv="${RESOLV_CONF:-/etc/resolv.conf}"
route_table="${ROUTE_TABLE:-/proc/net/route}"
servers="${DNS_SERVERS:-}"
if [ -z "$servers" ]; then
  # The default gateway, read from the kernel's routing table with shell builtins only. The first version ran `ip route`,
  # but the republished base image has no `ip` (the gateway was silently skipped, so only 1.1.1.1 was written and the lookup
  # failed exactly as before), and this image has no guarantee of awk either. /proc/net/route lists the gateway as 8 hex
  # digits, byte-reversed (192.168.64.1 is 0140A8C0); a default route has destination 00000000, and a gateway of 00000000
  # means "no gateway, on-link", which is not a server.
  gateway=""
  if [ -r "$route_table" ]; then
    while read -r _iface destination hexgw _rest; do
      if [ "$destination" = "00000000" ] && [ "$hexgw" != "00000000" ] && [ "${#hexgw}" = 8 ]; then
        rest=${hexgw#??}; b2=${rest%????}; rest=${rest#??}; b3=${rest%??}; b4=${rest#??}; b1=${hexgw%??????}
        gateway=$(printf '%d.%d.%d.%d' "0x$b4" "0x$b3" "0x$b2" "0x$b1" 2>/dev/null) || gateway=""
        break
      fi
    done < "$route_table"
  fi
  servers="${gateway:+$gateway }1.1.1.1"
fi
{
  for server in $servers; do echo "nameserver $server"; done
  echo "options timeout:2 attempts:2"
} > "$resolv"
# Bearer-token auth for a served agent. The token arrives as the environment variable AGENT_AUTH_TOKEN (so it is never on the `vessel run`
# command line) and is added to the `serve` command here, so no image has to change per agent. Without it nothing changes: the server runs
# with `--auth none`. Only a `serve` command gets it; `list`, `run` and the rest are left alone. Builtins only: the image has no other tools
# on the path this early (tests/test_docker_entrypoint.py runs this with an empty PATH).
if [ -n "${AGENT_AUTH_TOKEN:-}" ]; then
  case " $* " in
    *" serve "*) set -- "$@" --auth api-key --auth-token "$AGENT_AUTH_TOKEN" ;;
  esac
fi
exec "$@"
