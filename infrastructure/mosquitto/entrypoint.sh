#!/bin/sh
set -eu

: "${MQTT_REPLAY_PASS:?Set MQTT_REPLAY_PASS in .env}"
: "${MQTT_NODERED_PASS:?Set MQTT_NODERED_PASS in .env}"
: "${MQTT_HEALTH_PASS:?Set MQTT_HEALTH_PASS in .env}"

PASSWD_FILE="/mosquitto/data/passwd"
mkdir -p /mosquitto/data
: > "$PASSWD_FILE"
mosquitto_passwd -b "$PASSWD_FILE" replay "$MQTT_REPLAY_PASS"
mosquitto_passwd -b "$PASSWD_FILE" nodered "$MQTT_NODERED_PASS"
mosquitto_passwd -b "$PASSWD_FILE" health "$MQTT_HEALTH_PASS"
chown mosquitto:mosquitto "$PASSWD_FILE"
chmod 0600 "$PASSWD_FILE"

exec /usr/sbin/mosquitto -c /mosquitto/config/mosquitto.conf
