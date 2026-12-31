"""CLI helper to manage Voice-to-Text API keys in SQLite.

Examples:
    python manage_keys.py create "My App" --rpm 30 --origin https://myapp.com --ip 203.0.113.10
    python manage_keys.py list
    python manage_keys.py update 1 --rpm 120 --origin https://myapp.com
    python manage_keys.py revoke 1
"""
import argparse
import json
import os
import sys

from keys import KeyStore


def _csv_list(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    return [part.strip() for part in raw.split(",") if part.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage Voice-to-Text API keys")
    parser.add_argument(
        "--db",
        default=os.getenv("KEYS_DB_PATH", "data/keys.db"),
        help="Path to SQLite keys database (default: KEYS_DB_PATH or data/keys.db)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser("create", help="Create a new API key (prints raw key once)")
    p_create.add_argument("name", help="Human-readable client/app name")
    p_create.add_argument("--rpm", type=int, default=60, help="Requests per minute (0 = unlimited)")
    p_create.add_argument("--origin", action="append", default=[], help="Allowed origin (repeatable)")
    p_create.add_argument("--ip", action="append", default=[], help="Allowed IP or CIDR (repeatable)")

    p_list = sub.add_parser("list", help="List API keys and usage stats")
    p_list.add_argument("--active-only", action="store_true", help="Hide revoked keys")

    p_update = sub.add_parser("update", help="Update an existing API key")
    p_update.add_argument("id", type=int, help="Key ID")
    p_update.add_argument("--name", default=None, help="New name")
    p_update.add_argument("--rpm", type=int, default=None, help="New requests per minute (0 = unlimited)")
    p_update.add_argument("--origins", default=None, help="Comma-separated allowed origins (empty clears)")
    p_update.add_argument("--ips", default=None, help="Comma-separated allowed IPs/CIDRs (empty clears)")

    p_revoke = sub.add_parser("revoke", help="Revoke an API key by ID")
    p_revoke.add_argument("id", type=int, help="Key ID")

    args = parser.parse_args()
    store = KeyStore(args.db)

    try:
        if args.command == "create":
            raw_key, rec = store.create_key(
                args.name,
                rate_limit_rpm=args.rpm,
                allowed_origins=args.origin,
                allowed_ips=args.ip,
            )
            print("API key created (save this now, it will NOT be shown again):")
            print(raw_key)
            print(json.dumps(rec.to_dict(), indent=2))
            return 0

        if args.command == "list":
            records = store.list_keys(include_revoked=not args.active_only)
            if not records:
                print("No API keys found.")
                return 0
            print(json.dumps([r.to_dict() for r in records], indent=2))
            return 0

        if args.command == "update":
            rec = store.update_key(
                args.id,
                name=args.name,
                rate_limit_rpm=args.rpm,
                allowed_origins=_csv_list(args.origins),
                allowed_ips=_csv_list(args.ips),
            )
            if rec is None:
                print(f"Key id={args.id} not found.", file=sys.stderr)
                return 1
            print(json.dumps(rec.to_dict(), indent=2))
            return 0

        if args.command == "revoke":
            rec = store.revoke_key(args.id)
            if rec is None:
                print(f"Key id={args.id} not found.", file=sys.stderr)
                return 1
            print(f"Revoked key id={rec.id} ({rec.key_prefix}...)")
            print(json.dumps(rec.to_dict(), indent=2))
            return 0
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
