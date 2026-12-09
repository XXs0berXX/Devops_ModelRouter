# syntax=docker/dockerfile:1.7
# Egress allow-list proxy: the only path from the bank network to the internet.
FROM alpine:3.24

# hadolint ignore=DL3018
RUN apk upgrade --no-cache \
 && apk add --no-cache squid \
 && mkdir -p /var/cache/squid /var/run/squid \
 && chown -R squid:squid /var/cache/squid /var/run/squid

COPY squid.conf /etc/squid/squid.conf

USER squid
EXPOSE 3128

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD ["wget", "-q", "-O", "/dev/null", "http://127.0.0.1:3128/squid-internal-mgr/info"]

CMD ["squid", "-N", "-f", "/etc/squid/squid.conf"]
