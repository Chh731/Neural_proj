"""Lightweight HTTP JSON API & GitHub Marketplace webhook server for PyNML."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import random
import subprocess
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Sequence
from urllib.parse import parse_qs, urlparse

from .cli import STAGES, _build_stage_commands, _check_prerequisites, resolve_stage
from .network import sample_cell_location
from .paths import (
    CATALOGED_CELLS_FILE,
    NET_FILES_DIR,
    PROJECT_ROOT,
    STAGE_DIRS,
    discover_network_ids,
    get_gt_params_file,
    get_nest_results_pkl,
    get_net_params_file,
    get_network_summary_file,
    get_yaml_params_file,
)


def _network_status(network_id: str) -> Dict[str, Any]:
    return {
        "network_id": network_id,
        "nml": (NET_FILES_DIR / f"{network_id}.net.nml").exists(),
        "summary": get_network_summary_file(network_id).exists(),
        "params": get_net_params_file(network_id).exists(),
        "yaml": get_yaml_params_file(network_id).exists(),
        "gt": get_gt_params_file(network_id).exists(),
        "nest": get_nest_results_pkl(network_id).exists(),
    }


def _verify_github_signature(payload: bytes, signature_header: Optional[str], secret: str) -> bool:
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature_header)


class PyNMLRequestHandler(BaseHTTPRequestHandler):
    server_version = "PyNMLServer/0.1"

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> tuple[bytes, Dict[str, Any]]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        data = json.loads(raw.decode("utf-8")) if raw else {}
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return raw, data

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        sys.stderr.write(f"[pynml-server] {self.address_string()} - {format % args}\n")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)

        if parsed.path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "project_root": str(PROJECT_ROOT),
                    "networks_count": len(discover_network_ids()),
                },
            )
            return

        if parsed.path == "/stages":
            self._send_json(
                HTTPStatus.OK,
                {
                    "stages": [
                        {
                            "number": s.number,
                            "key": s.key,
                            "description": s.description,
                            "exists": STAGE_DIRS[s.key].exists(),
                        }
                        for s in STAGES
                    ]
                },
            )
            return

        if parsed.path == "/status":
            model = query.get("model", [None])[0]
            nets = [model] if model else discover_network_ids()
            self._send_json(
                HTTPStatus.OK,
                {
                    "cataloged_cells": CATALOGED_CELLS_FILE.exists(),
                    "networks": [_network_status(net) for net in nets],
                },
            )
            return

        if parsed.path == "/spatial/sample":
            cell_id = query.get("cell_id", ["L5_TTPC1_cADpyr232"])[0]
            layer_id = query.get("layer_id", ["L5"])[0]
            region_id = query.get("region_id", [None])[0]
            seed = query.get("seed", [None])[0]
            rng = random.Random(int(seed)) if seed is not None else None
            x, y, z = sample_cell_location(cell_id, layer_id, region_id=region_id, rng=rng)
            self._send_json(
                HTTPStatus.OK,
                {
                    "cell_id": cell_id,
                    "layer_id": layer_id,
                    "region_id": region_id,
                    "location": {"x": x, "y": y, "z": z, "unit": "um"},
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {parsed.path}"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)

        try:
            raw, body = self._read_json()
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return

        if parsed.path == "/api/github/marketplace":
            secret = os.environ.get("GITHUB_MARKETPLACE_WEBHOOK_SECRET", "")
            if secret:
                sig = self.headers.get("X-Hub-Signature-256")
                if not _verify_github_signature(raw, sig, secret):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid webhook signature"})
                    return
            event = self.headers.get("X-GitHub-Event", "marketplace_purchase")
            action = body.get("action")
            account = (body.get("marketplace_purchase") or {}).get("account", {}).get("login")
            plan = (body.get("marketplace_purchase") or {}).get("plan", {}).get("name")
            self._send_json(
                HTTPStatus.OK,
                {
                    "received": True,
                    "event": event,
                    "action": action,
                    "account": account,
                    "plan": plan,
                },
            )
            return

        if parsed.path == "/run":
            api_token = os.environ.get("PYNML_API_TOKEN", "")
            if api_token:
                auth = self.headers.get("Authorization", "")
                if auth != f"Bearer {api_token}":
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
                    return

            raw_stages = body.get("stages") or []
            if isinstance(raw_stages, str):
                raw_stages = [s.strip() for s in raw_stages.split(",") if s.strip()]
            if not raw_stages:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing 'stages' list"})
                return

            ns = argparse.Namespace(
                model=body.get("model"),
                regional=bool(body.get("regional", False)),
                dry_run=bool(body.get("dry_run", True)),
                skip_checks=bool(body.get("skip_checks", False)),
                make_gif=bool(body.get("make_gif", False)),
                stimulus=body.get("stimulus", "animate"),
                output=body.get("output"),
                scale_factor=body.get("scale_factor"),
                short=bool(body.get("short", False)),
            )

            results = []
            try:
                for tok in raw_stages:
                    stage = resolve_stage(str(tok))
                    missing = [] if ns.skip_checks else _check_prerequisites(stage, ns.model)
                    if missing and not ns.dry_run:
                        self._send_json(
                            HTTPStatus.PRECONDITION_FAILED,
                            {"error": "Missing prerequisites", "stage": stage.key, "missing": missing},
                        )
                        return
                    cmds = _build_stage_commands(stage, ns)
                    stage_entry: Dict[str, Any] = {
                        "stage": stage.key,
                        "missing_prerequisites": missing,
                        "commands": [" ".join(c) for c in cmds],
                        "executed": not ns.dry_run,
                    }
                    if not ns.dry_run:
                        outputs = []
                        for cmd in cmds:
                            proc = subprocess.run(
                                cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=True
                            )
                            outputs.append({"returncode": proc.returncode, "stdout_tail": proc.stdout[-1000:]})
                        stage_entry["outputs"] = outputs
                    results.append(stage_entry)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.OK, {"dry_run": ns.dry_run, "results": results})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {parsed.path}"})


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the PyNML HTTP API & Marketplace webhook server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    args = parser.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), PyNMLRequestHandler)
    print(f"PyNML server listening on http://{args.host}:{args.port} (PROJECT_ROOT={PROJECT_ROOT})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
