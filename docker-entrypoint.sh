#!/bin/sh
# vessel's own DNS relay (the address in /etc/resolv.conf on this network,
# e.g. 192.168.64.5) never actually listens (confirmed by hand, PROJECT.md
# §4) — every hostname resolution from inside a vessel container's own
# network namespace fails with "Temporary failure in name resolution",
# regardless of base image, registry, or vessel-level config. The runtime
# bind-mounts /etc/resolv.conf fresh at container *start*, not build time,
# so a Dockerfile RUN step patching it would just get silently overwritten
# the moment a real container actually starts — this has to happen here,
# in the entrypoint, immediately before the real process execs. Confirmed
# by hand: outbound UDP/53 itself is not blocked — pointing resolv.conf at
# a real public resolver resolves real hostnames correctly; only vessel's
# own relay is dead.
echo 'nameserver 1.1.1.1' > /etc/resolv.conf
exec "$@"
