#!/usr/bin/env python3
"""Serve one explicitly selected HTML report, never its parent directory."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import hashlib
import os
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


class ReportHandler(BaseHTTPRequestHandler):
    server_version = 'EEGReport/1.0'
    sys_version = ''

    def __init__(self, *args, report: Path, navigation: Path | None = None,
                 extra_reports: tuple[Path, ...] = (), viz_index: Path | None = None, **kwargs):
        self.report = report
        self.navigation = navigation
        self.extra_reports = extra_reports
        self.viz_index = viz_index
        self.script_policy = ''
        super().__init__(*args, **kwargs)

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('X-Frame-Options', 'SAMEORIGIN')
        self.send_header('Content-Security-Policy',
                         "default-src 'none'; style-src 'unsafe-inline'; img-src data:; "
                         "base-uri 'none'; frame-ancestors 'self'; form-action 'none'; "
                         + self.script_policy)
        super().end_headers()

    def serve_report(self, head_only=False):
        route = unquote(urlsplit(self.path).path)
        routes = ('/', '/report.html')
        selected = self.report
        if self.navigation is not None:
            routes += ('/index.html', '/' + self.report.name)
        if self.viz_index is not None:
            routes += ('/index.html',)
        is_navigation = self.navigation is not None and route == '/_nav.js'
        extra = next((p for p in self.extra_reports if route == '/' + p.name), None)
        if route == '/index.html' and self.viz_index is not None:
            selected = self.viz_index
        elif extra is not None:
            selected = extra
        if route not in routes and not is_navigation and extra is None:
            self.send_error(404)
            return
        try:
            # Reopening allows the same published URL to show regenerated reports.
            content = (self.navigation if is_navigation else selected).read_bytes()
        except OSError:
            self.send_error(503, 'Report is currently unavailable')
            return
        if self.navigation is not None and not is_navigation:
            # Authorize only the exact inline scripts in this selected local report.
            scripts = re.findall(r'<script\b[^>]*>(.*?)</script\s*>',
                                 content.decode('utf-8'), flags=re.I | re.S)
            hashes = ["'sha256-" + base64.b64encode(hashlib.sha256(s.encode()).digest()).decode()
                      + "'" for s in scripts if s.strip()]
            self.script_policy = "script-src 'self' " + ' '.join(hashes) + ';'
        self.send_response(200)
        content_type = 'application/javascript' if is_navigation else 'text/html'
        self.send_header('Content-Type', content_type + '; charset=utf-8')
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        if not head_only:
            self.wfile.write(content)

    def do_GET(self):
        self.serve_report()

    def do_HEAD(self):
        self.serve_report(head_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--state-file', type=Path)
    parser.add_argument('--viz-navigation', type=Path,
                        help='Explicit _nav.js file; also enables hashed inline report scripts')
    parser.add_argument('--extra-report', type=Path, action='append', default=[],
                        help='Additional explicitly whitelisted HTML report, served by basename')
    parser.add_argument('--viz-index', type=Path, help='Explicit generated HTML index')
    args = parser.parse_args()
    report = args.report.resolve(strict=True)
    if not report.is_file() or report.suffix.lower() != '.html':
        parser.error('--report must be an existing HTML file')
    navigation = args.viz_navigation.resolve(strict=True) if args.viz_navigation else None
    if navigation is not None and (not navigation.is_file() or navigation.name != '_nav.js'):
        parser.error('--viz-navigation must select an existing _nav.js file')
    extra_reports = tuple(p.resolve(strict=True) for p in args.extra_report)
    viz_index = args.viz_index.resolve(strict=True) if args.viz_index else None
    for candidate in (*extra_reports, *((viz_index,) if viz_index else ())):
        if not candidate.is_file() or candidate.suffix.lower() != '.html':
            parser.error('Extra reports and index must select existing HTML files')
    with ThreadingHTTPServer((args.host, args.port),
                             partial(ReportHandler, report=report, navigation=navigation,
                                     extra_reports=extra_reports, viz_index=viz_index)) as server:
        server.daemon_threads = True
        state = {'pid': os.getpid(), 'host': args.host, 'port': server.server_port,
                 'report': str(report), 'routes': ['/', '/report.html'],
                 'started_utc': datetime.now(timezone.utc).isoformat()}
        if navigation is not None:
            state['routes'] += ['/index.html', '/' + report.name, '/_nav.js']
        state['routes'] += ['/' + p.name for p in extra_reports]
        if args.state_file:
            args.state_file.parent.mkdir(parents=True, exist_ok=True)
            args.state_file.write_text(json.dumps(state, indent=2) + '\n')
        print(json.dumps(state), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
