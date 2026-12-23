FROM ghcr.io/n8n-io/n8n:latest

USER root

# Restore apk from the standard Alpine image
COPY --from=alpine /sbin/apk /sbin/apk
COPY --from=alpine /usr/lib/libapk.so* /usr/lib/
COPY --from=alpine /etc/apk /etc/apk

RUN apk add --no-cache \
    python3 \
    py3-pip \
    build-base \
    python3-dev \
    libffi-dev \
    openssl-dev

RUN python3 -m pip install --no-cache-dir --break-system-packages \
    alpaca-py \
    pandas \
    tabulate

RUN apk add --no-cache tini

USER node
