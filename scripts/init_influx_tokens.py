"""Provision least-privilege InfluxDB 2 read-only and write-only tokens into .env (§11.2 / F8)."""

from __future__ import annotations

import os
from pathlib import Path

import requests
from influxdb_client import InfluxDBClient, Permission, PermissionResource
from influxdb_client.domain.authorization import Authorization

ROOT = Path(__file__).resolve().parents[1]


def _load_env() -> dict[str, str]:
    env_path = ROOT / ".env"
    out: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _upsert_env(updates: dict[str, str]) -> None:
    env_path = ROOT / ".env"
    lines = env_path.read_text(encoding="utf-8").splitlines()
    seen = set()
    new_lines = []
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
        if key in updates:
            new_lines.append(f"{key}={updates[key]}")
            seen.add(key)
        else:
            new_lines.append(line)
    for k, v in updates.items():
        if k not in seen:
            new_lines.append(f"{k}={v}")
    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def main() -> int:
    os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
    env = _load_env()
    url = "http://127.0.0.1:8086"
    org_name = env.get("INFLUX_ORG", "predictive-maintenance")
    bucket_name = env.get("INFLUX_BUCKET", "engine-metrics")
    admin_token = env["INFLUX_TOKEN"]

    with InfluxDBClient(url=url, token=admin_token, org=org_name) as client:
        org = next(o for o in client.organizations_api().find_organizations() if o.name == org_name)
        bkt = client.buckets_api().find_bucket_by_name(bucket_name)
        auth_api = client.authorizations_api()

        # Remove previous CycleLeft scoped tokens to keep idempotent
        for existing in auth_api.find_authorizations():
            if existing.description in ("cycleleft-read-only", "cycleleft-write-only"):
                auth_api.delete_authorization(existing)

        read_perm = Permission(
            action="read",
            resource=PermissionResource(type="buckets", id=bkt.id, org_id=org.id),
        )
        # Write-only token scoped to buckets (supports engine-metrics and ephemeral engine-metrics-test)
        write_perm = Permission(
            action="write",
            resource=PermissionResource(type="buckets", org_id=org.id),
        )

        ro = auth_api.create_authorization(
            authorization=Authorization(org_id=org.id, permissions=[read_perm], description="cycleleft-read-only")
        )
        wo = auth_api.create_authorization(
            authorization=Authorization(org_id=org.id, permissions=[write_perm], description="cycleleft-write-only")
        )

    _upsert_env({"INFLUX_READ_TOKEN": ro.token, "INFLUX_WRITE_TOKEN": wo.token})

    # Verify least-privilege enforcement without printing any token
    s = requests.Session()
    s.trust_env = False
    r_write_with_ro = s.post(
        f"{url}/api/v2/write?org={org_name}&bucket={bucket_name}",
        headers={"Authorization": f"Token {ro.token}"},
        data="probe val=1",
        timeout=5,
    )
    r_read_with_wo = s.post(
        f"{url}/api/v2/query?org={org_name}",
        headers={"Authorization": f"Token {wo.token}", "Content-Type": "application/vnd.flux"},
        data=f'from(bucket:"{bucket_name}") |> range(start: -1m) |> limit(n:1)',
        timeout=5,
    )
    print(f"INFLUX_RO_WRITE_DENIED: status={r_write_with_ro.status_code}")
    print(f"INFLUX_WO_READ_DENIED: status={r_read_with_wo.status_code}")
    assert r_write_with_ro.status_code in (401, 403), f"RO token unexpectedly wrote: {r_write_with_ro.status_code}"
    assert r_read_with_wo.status_code in (401, 403, 404), f"WO token unexpectedly read: {r_read_with_wo.status_code}"
    print("OK: Least-privilege InfluxDB tokens created and verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
