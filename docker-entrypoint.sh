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
servers="${DNS_SERVERS:-}"
if [ -z "$servers" ]; then
  gateway=$(ip route 2>/dev/null | awk '/^default/ { for (i = 1; i < NF; i++) if ($i == "via") { print $(i + 1); exit } }')
  servers="${gateway:+$gateway }1.1.1.1"
fi
{
  for server in $servers; do echo "nameserver $server"; done
  echo "options timeout:2 attempts:2"
} > "$resolv"
exec "$@"
