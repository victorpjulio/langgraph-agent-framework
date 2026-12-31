#!/bin/sh
# Optionally patches /etc/resolv.conf at container start to fix DNS on
# networks where the container's resolver can't reach public DNS.
#
# This is OPT-IN: it only runs when FIX_DNS is set (e.g. FIX_DNS=1).
# It is not run by default because the behaviour is untested under stock
# Docker and could overwrite a working resolver with a broken one.
#
# You can set the resolver addresses directly via DNS_SERVERS (space
# separated), or let the entrypoint auto-detect the default gateway.
#
# The runtime must bind-mount /etc/resolv.conf fresh at start, not build
# time — the container runtime does this, so a Dockerfile RUN step would
# get silently overwritten. This has to happen in the entrypoint.
resolv="${RESOLV_CONF:-/etc/resolv.conf}"
route_table="${ROUTE_TABLE:-/proc/net/route}"
if [ -n "${FIX_DNS:-}" ]; then
  servers="${DNS_SERVERS:-}"
  if [ -z "$servers" ]; then
    # The default gateway, read from the kernel's routing table with shell builtins only. The first version ran `ip route`,
    # but the republished base image has no `ip` (the gateway was silently skipped, so only 1.1.1.1 was written and the lookup
    # failed exactly as before), and this image has no guarantee of awk either. /proc/net/route lists the gateway as 8 hex
    # digits, byte-reversed (e.g., 10.0.0.1 is 0100000A); a default route has destination 00000000, and a gateway of 00000000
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
fi
# Bearer-token auth for a served agent. The token arrives as the environment variable AGENT_AUTH_TOKEN (so it is never on the `docker run`
# command line) and is added to the `serve` command here, so no image has to change per agent. Without it nothing changes: the server runs
# with `--auth none`. Only a `serve` command gets it; `list`, `run` and the rest are left alone. Builtins only: the image has no other tools
# on the path this early (tests/test_docker_entrypoint.py runs this with an empty PATH).
if [ -n "${AGENT_AUTH_TOKEN:-}" ]; then
  case " $* " in
    *" serve "*) set -- "$@" --auth api-key --auth-token "$AGENT_AUTH_TOKEN" ;;
  esac
fi
# Vector index + embedding config for long-term memory. These arrive as
# environment variables (so they never leak into the `docker run` command
# line or image metadata) and are injected only when the command includes
# `serve`. $STORE_DB is required; the rest are optional but recommended
# together (--store-index + --store-embed-provider + --store-embed-model).
if [ -n "${STORE_DB:-}" ]; then
  case " $* " in
    *" serve "*)
      set -- "$@" --store-db "$STORE_DB"
      [ -n "${STORE_INDEX:-}" ] && set -- "$@" --store-index "$STORE_INDEX"
      [ -n "${STORE_EMBED_PROVIDER:-}" ] && set -- "$@" --store-embed-provider "$STORE_EMBED_PROVIDER"
      [ -n "${STORE_EMBED_MODEL:-}" ] && set -- "$@" --store-embed-model "$STORE_EMBED_MODEL"
      ;;
  esac
fi
exec "$@"
