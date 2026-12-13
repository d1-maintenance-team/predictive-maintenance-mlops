#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CERT_DIR="${SCRIPT_DIR}/certs"
mkdir -p "${CERT_DIR}"

OPENSSL_BIN="${OPENSSL_BIN:-openssl}"
if ! command -v "${OPENSSL_BIN}" >/dev/null 2>&1; then
  if [ -x "/usr/bin/openssl" ]; then
    OPENSSL_BIN="/usr/bin/openssl"
  else
    echo "openssl not found in PATH" >&2
    exit 1
  fi
fi

unset OPENSSL_CONF
cd "${CERT_DIR}"

# 1. Local CA
"${OPENSSL_BIN}" genrsa -out ca.key 2048
MSYS_NO_PATHCONV=1 "${OPENSSL_BIN}" req -x509 -new -nodes -key ca.key -sha256 -days 825 \
  -subj "/CN=D1-Local-CA" \
  -out ca.crt

# 2. Server key and CSR with SANs for Docker + localhost
cat > server.ext <<'EOF'
authorityKeyIdentifier=keyid,issuer
basicConstraints=CA:FALSE
keyUsage = digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = @alt_names

[alt_names]
DNS.1 = mosquitto
DNS.2 = localhost
IP.1 = 127.0.0.1
EOF

"${OPENSSL_BIN}" genrsa -out server.key 2048
MSYS_NO_PATHCONV=1 "${OPENSSL_BIN}" req -new -key server.key \
  -subj "/CN=mosquitto" \
  -out server.csr

"${OPENSSL_BIN}" x509 -req -in server.csr \
  -CA ca.crt -CAkey ca.key -CAcreateserial \
  -out server.crt -days 825 -sha256 \
  -extfile server.ext

rm -f server.csr server.ext ca.srl
chmod 644 ca.crt server.crt server.key
echo "Generated local CA and Mosquitto server certificate in ${CERT_DIR}"
