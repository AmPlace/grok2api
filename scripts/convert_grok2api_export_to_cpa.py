#!/usr/bin/env python3
"""Convert Grok2API Grok Build exports into CLIProxyAPI xAI auth files.

The converter accepts one or more export files, so exports split into multiple
batches can be migrated in one run. It only uses the Python standard library.

Examples:
  python3 scripts/convert_grok2api_export_to_cpa.py export.json -o ./cpa-auths
  python3 scripts/convert_grok2api_export_to_cpa.py export-*.json -o ./cpa-auths
  python3 scripts/convert_grok2api_export_to_cpa.py export.json -o ./cpa-auths --dry-run

Each output JSON file follows CLIProxyAPI's current xAI OAuth token schema.
Secrets are never printed or included in the migration report.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse


XAI_CLIENT_ID = "b1a00492-073a-47ea-816f-4c329264a828"
XAI_BASE_URL = "https://api.x.ai/v1"
XAI_TOKEN_ENDPOINT = "https://auth.x.ai/oauth2/token"
SUPPORTED_PROVIDERS = {"", "grok_build", "xai"}
TOKEN_KEYS = {"access_token", "refresh_token", "id_token"}


class ConversionError(Exception):
    """Raised for an invalid input document or unsafe output operation."""


@dataclass
class Candidate:
    source: str
    source_index: int
    raw: dict[str, Any]
    access_token: str
    refresh_token: str
    id_token: str
    token_type: str
    email: str
    subject: str
    expired: str
    expiry_epoch: float
    expires_in: int

    def identity_keys(self) -> list[str]:
        keys: list[str] = []
        for kind, value in (
            ("subject", self.subject),
            ("email", self.email.lower()),
            ("refresh", self.refresh_token),
            ("access", self.access_token),
        ):
            if value:
                digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
                keys.append(f"{kind}:{digest}")
        return keys

    def selection_score(self, order: int) -> tuple[int, int, float, int]:
        # Prefer renewable credentials, then a usable current access token,
        # then the latest expiry and finally the newest occurrence.
        return (
            int(bool(self.refresh_token)),
            int(bool(self.access_token)),
            self.expiry_epoch,
            order,
        )


class DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def integer(value: Any) -> int:
    if isinstance(value, bool) or value is None or value == "":
        return 0
    try:
        return max(0, int(float(value)))
    except (TypeError, ValueError):
        return 0


def decode_jwt_claims(token: str) -> dict[str, Any]:
    parts = token.split(".")
    if len(parts) < 2:
        return {}
    try:
        payload = parts[1] + "=" * (-len(parts[1]) % 4)
        decoded = base64.urlsafe_b64decode(payload.encode("ascii"))
        claims = json.loads(decoded.decode("utf-8"))
        return claims if isinstance(claims, dict) else {}
    except (ValueError, UnicodeError, json.JSONDecodeError):
        return {}


def parse_datetime(value: Any) -> tuple[str, float]:
    raw = text(value)
    if not raw:
        return "", 0.0
    normalized = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        parsed = dt.datetime.fromisoformat(normalized)
    except ValueError:
        return "", 0.0
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    parsed = parsed.astimezone(dt.timezone.utc)
    return parsed.isoformat(timespec="seconds").replace("+00:00", "Z"), parsed.timestamp()


def expiry_from_entry(entry: dict[str, Any], claims: dict[str, Any]) -> tuple[str, float, int]:
    for key in ("expires_at", "expired", "expiry", "expire", "expires"):
        expired, epoch = parse_datetime(entry.get(key))
        if expired:
            # Do not synthesize a changing expires_in from an absolute expiry.
            # Keeping output deterministic makes repeated conversions idempotent.
            return expired, epoch, 0

    expires_in = integer(entry.get("expires_in"))
    if expires_in > 0:
        expiry = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=expires_in)
        return expiry.isoformat(timespec="seconds").replace("+00:00", "Z"), expiry.timestamp(), expires_in

    exp = claims.get("exp")
    try:
        epoch = float(exp)
    except (TypeError, ValueError):
        return "", 0.0, 0
    if epoch <= 0:
        return "", 0.0, 0
    expiry = dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc)
    return expiry.isoformat(timespec="seconds").replace("+00:00", "Z"), epoch, 0


def normalize_entry(
    entry: Any,
    source: str,
    source_index: int,
    include_access_only: bool,
) -> Candidate:
    if not isinstance(entry, dict):
        raise ConversionError("账号条目不是 JSON 对象")

    provider = text(entry.get("provider") or entry.get("type")).lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise ConversionError(f"不支持的 provider/type: {provider}")

    client_id = text(entry.get("client_id"))
    if client_id and client_id != XAI_CLIENT_ID:
        raise ConversionError("OAuth client_id 与 CPA 的 xAI 客户端不兼容")

    access_token = text(entry.get("access_token"))
    refresh_token = text(entry.get("refresh_token"))
    id_token = text(entry.get("id_token"))
    if not refresh_token and not (include_access_only and access_token):
        raise ConversionError("缺少 refresh_token（如需迁移仅 access token 的记录，请加 --include-access-only）")
    if not access_token and not refresh_token:
        raise ConversionError("缺少 access_token 和 refresh_token")

    claims = decode_jwt_claims(id_token or access_token)
    email = text(entry.get("email") or claims.get("email"))
    subject = text(
        entry.get("sub")
        or entry.get("user_id")
        or entry.get("principal_id")
        or claims.get("sub")
    )
    expired, expiry_epoch, expires_in = expiry_from_entry(entry, claims)
    if not access_token and refresh_token:
        # Make CPA's refresh scheduler renew a refresh-only credential before use.
        expired = "1970-01-01T00:00:00Z"
        expiry_epoch = 0.0
        expires_in = 0

    return Candidate(
        source=source,
        source_index=source_index,
        raw=entry,
        access_token=access_token,
        refresh_token=refresh_token,
        id_token=id_token,
        token_type=text(entry.get("token_type")) or "Bearer",
        email=email,
        subject=subject,
        expired=expired,
        expiry_epoch=expiry_epoch,
        expires_in=expires_in,
    )


def iter_json_values(data: str, source: str) -> Iterable[Any]:
    decoder = json.JSONDecoder()
    offset = 0
    length = len(data)
    while offset < length:
        while offset < length and data[offset].isspace():
            offset += 1
        if offset >= length:
            return
        try:
            value, offset = decoder.raw_decode(data, offset)
        except json.JSONDecodeError as exc:
            raise ConversionError(
                f"{source}:{exc.lineno}:{exc.colno}: JSON 解析失败: {exc.msg}"
            ) from exc
        yield value


def flatten_document(value: Any, source: str) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        if "accounts" in value:
            accounts = value["accounts"]
            if not isinstance(accounts, list):
                raise ConversionError(f"{source}: accounts 必须是数组")
            return accounts
        if TOKEN_KEYS.intersection(value):
            return [value]
        raise ConversionError(f"{source}: JSON 对象中没有 accounts 或 OAuth token 字段")
    if isinstance(value, list):
        return value
    raise ConversionError(f"{source}: 顶层 JSON 必须是对象或数组")


def expand_inputs(values: list[str], output_dir: Path) -> list[Path | None]:
    result: list[Path | None] = []
    seen: set[str] = set()
    output_resolved = output_dir.resolve()
    for value in values:
        if value == "-":
            if "<stdin>" not in seen:
                result.append(None)
                seen.add("<stdin>")
            continue
        path = Path(value).expanduser()
        candidates = sorted(path.glob("*.json")) if path.is_dir() else [path]
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved == output_resolved or output_resolved in resolved.parents:
                continue
            key = str(resolved)
            if key not in seen:
                result.append(candidate)
                seen.add(key)
    return result


def load_entries(inputs: list[Path | None]) -> tuple[list[tuple[str, int, Any]], list[str]]:
    loaded: list[tuple[str, int, Any]] = []
    errors: list[str] = []
    for path in inputs:
        source = "<stdin>" if path is None else str(path)
        try:
            if path is None:
                data = sys.stdin.read()
            else:
                data = path.read_text(encoding="utf-8-sig")
            source_index = 0
            for value in iter_json_values(data, source):
                for entry in flatten_document(value, source):
                    source_index += 1
                    loaded.append((source, source_index, entry))
        except (OSError, UnicodeError, ConversionError) as exc:
            errors.append(str(exc))
    return loaded, errors


def deduplicate(candidates: list[Candidate]) -> tuple[list[Candidate], int]:
    if not candidates:
        return [], 0
    groups = DisjointSet(len(candidates))
    first_by_key: dict[str, int] = {}
    for index, candidate in enumerate(candidates):
        for key in candidate.identity_keys():
            previous = first_by_key.setdefault(key, index)
            groups.union(index, previous)

    members: dict[int, list[int]] = {}
    for index in range(len(candidates)):
        members.setdefault(groups.find(index), []).append(index)

    selected: list[tuple[int, Candidate]] = []
    for indexes in members.values():
        best = max(indexes, key=lambda item: candidates[item].selection_score(item))
        selected.append((best, candidates[best]))
    selected.sort(key=lambda item: item[0])
    return [candidate for _, candidate in selected], len(candidates) - len(selected)


def sanitize_segment(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9@._-]", "-", value.strip())
    cleaned = cleaned.strip("-")
    return cleaned[:180]


def stable_digest(candidate: Candidate) -> str:
    material = candidate.subject or candidate.email.lower() or candidate.refresh_token or candidate.access_token
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]


def allocate_filenames(candidates: list[Candidate]) -> list[str]:
    used: set[str] = set()
    filenames: list[str] = []
    for candidate in candidates:
        segment = sanitize_segment(candidate.email or candidate.subject)
        if not segment:
            segment = stable_digest(candidate)
        base = f"xai-{segment}"
        name = f"{base}.json"
        if name.lower() in used:
            name = f"{base}-{stable_digest(candidate)}.json"
        suffix = 2
        while name.lower() in used:
            name = f"{base}-{stable_digest(candidate)}-{suffix}.json"
            suffix += 1
        used.add(name.lower())
        filenames.append(name)
    return filenames


def make_payload(candidate: Candidate, proxy_url: str) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": "xai",
        "access_token": candidate.access_token,
        "refresh_token": candidate.refresh_token,
        "token_type": candidate.token_type,
        "base_url": XAI_BASE_URL,
        "token_endpoint": XAI_TOKEN_ENDPOINT,
        "auth_kind": "oauth",
    }
    if candidate.id_token:
        payload["id_token"] = candidate.id_token
    if candidate.expired:
        payload["expired"] = candidate.expired
    if candidate.expires_in > 0:
        payload["expires_in"] = candidate.expires_in
    if candidate.email:
        payload["email"] = candidate.email
    if candidate.subject:
        payload["sub"] = candidate.subject
    if proxy_url:
        payload["proxy_url"] = proxy_url
    return payload


def encoded_payload(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def atomic_write(path: Path, data: bytes, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists() and not overwrite:
            raise ConversionError(f"目标文件已存在且内容不同: {path}")
        os.replace(temporary_path, path)
        os.chmod(path, 0o600)
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass


def mask_identity(candidate: Candidate) -> str:
    if candidate.email:
        local, separator, domain = candidate.email.partition("@")
        if separator:
            visible = local[:2]
            return f"{visible}{'*' * max(3, len(local) - len(visible))}@{domain}"
    value = candidate.subject
    if value:
        return f"{value[:4]}***{value[-4:]}" if len(value) > 8 else "***"
    return "(无邮箱/用户 ID)"


def validate_proxy_url(value: str) -> str:
    value = value.strip()
    if not value:
        return ""
    parsed = urlparse(value)
    if parsed.scheme.lower() not in {"http", "https", "socks5", "socks5h"} or not parsed.hostname:
        raise argparse.ArgumentTypeError("代理地址必须是 http(s):// 或 socks5(h):// URL")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="把 Grok2API Grok Build 账号导出转换成 CPA/CLIProxyAPI xAI auth JSON 文件。"
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="一个或多个导出 JSON；也可传目录（读取其中 *.json）或 -（stdin）",
    )
    parser.add_argument("-o", "--output-dir", required=True, help="CPA 的 auth-dir 或一个新的暂存目录")
    parser.add_argument(
        "--report",
        help="迁移报告路径；默认写在输出目录旁边，绝不会写入 CPA auth-dir",
    )
    parser.add_argument("--proxy-url", type=validate_proxy_url, default="", help="给每个 CPA 账号设置独立代理")
    parser.add_argument("--include-access-only", action="store_true", help="也迁移没有 refresh_token 的临时账号")
    parser.add_argument("--overwrite", action="store_true", help="覆盖同名但内容不同的既有 CPA auth 文件")
    parser.add_argument("--dry-run", action="store_true", help="只解析、校验和统计，不写任何文件")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir).expanduser()
    report_path = (
        Path(args.report).expanduser()
        if args.report
        else output_dir.parent / f"{output_dir.name}-migration-report.json"
    )
    if report_path.resolve() == output_dir.resolve() or output_dir.resolve() in report_path.resolve().parents:
        print("错误: 迁移报告不能放进 CPA auth-dir（CPA 会把其中所有 .json 当成账号）", file=sys.stderr)
        return 2

    input_paths = expand_inputs(args.inputs, output_dir)
    if not input_paths:
        print("错误: 没有找到输入 JSON 文件", file=sys.stderr)
        return 2

    entries, document_errors = load_entries(input_paths)
    candidates: list[Candidate] = []
    rejected: list[dict[str, Any]] = []
    for source, source_index, entry in entries:
        try:
            candidates.append(
                normalize_entry(entry, source, source_index, args.include_access_only)
            )
        except ConversionError as exc:
            rejected.append({"source": source, "source_index": source_index, "reason": str(exc)})

    selected, duplicate_count = deduplicate(candidates)
    filenames = allocate_filenames(selected)
    plans: list[tuple[Path, bytes, Candidate]] = []
    unchanged = 0
    conflicts: list[str] = []
    for candidate, filename in zip(selected, filenames):
        path = output_dir / filename
        data = encoded_payload(make_payload(candidate, args.proxy_url))
        if path.exists():
            try:
                if path.read_bytes() == data:
                    unchanged += 1
                    continue
            except OSError as exc:
                conflicts.append(f"无法读取目标文件 {path}: {exc}")
                continue
            if not args.overwrite:
                conflicts.append(f"目标文件已存在且内容不同: {path}")
                continue
        plans.append((path, data, candidate))

    if conflicts:
        print("错误: 写入前检查发现目标冲突；未写入任何账号文件。", file=sys.stderr)
        for conflict in conflicts[:20]:
            print(f"  - {conflict}", file=sys.stderr)
        if len(conflicts) > 20:
            print(f"  - 其余 {len(conflicts) - 20} 个冲突已省略", file=sys.stderr)
        print("确认要替换旧文件时请重新执行并加 --overwrite。", file=sys.stderr)
        return 3

    report = {
        "format": "grok2api-to-cliproxyapi-xai-v1",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "dry_run": bool(args.dry_run),
        "input_files": ["<stdin>" if path is None else str(path) for path in input_paths],
        "counts": {
            "input_entries": len(entries),
            "valid_entries": len(candidates),
            "unique_accounts": len(selected),
            "duplicates_removed": duplicate_count,
            "rejected_entries": len(rejected),
            "document_errors": len(document_errors),
            "new_or_updated_files": len(plans),
            "unchanged_files": unchanged,
        },
        "accounts": [
            {
                "file": filename,
                "identity": mask_identity(candidate),
                "source": candidate.source,
                "source_index": candidate.source_index,
                "renewable": bool(candidate.refresh_token),
                "expired": candidate.expired,
            }
            for candidate, filename in zip(selected, filenames)
        ],
        "rejected": rejected,
        "document_errors": document_errors,
    }

    if not args.dry_run:
        try:
            for path, data, _candidate in plans:
                atomic_write(path, data, args.overwrite)
            atomic_write(report_path, encoded_payload(report), overwrite=True)
        except (OSError, ConversionError) as exc:
            print(f"错误: 写文件失败: {exc}", file=sys.stderr)
            return 4

    print(f"输入条目: {len(entries)}")
    print(f"有效条目: {len(candidates)}")
    print(f"去重后账号: {len(selected)}（移除重复 {duplicate_count}）")
    print(f"拒绝条目: {len(rejected)}；文件解析错误: {len(document_errors)}")
    if args.dry_run:
        print(f"试运行完成：预计写入/更新 {len(plans)} 个账号文件，未写磁盘。")
    else:
        print(f"账号目录: {output_dir}")
        print(f"写入/更新: {len(plans)}；内容未变化: {unchanged}")
        print(f"迁移报告: {report_path}")
    if not selected:
        return 2
    return 2 if rejected or document_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
