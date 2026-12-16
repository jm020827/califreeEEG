from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest


@pytest.fixture
def report_server(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from serve_experiment_report import ReportHandler
    report = tmp_path / 'report.html'
    report.write_text('<!doctype html><title>보고서</title><p>공개 결과</p>')
    (tmp_path / 'private.json').write_text('{"private":true}')
    server = ThreadingHTTPServer(('127.0.0.1', 0), partial(ReportHandler, report=report))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_port, report
    server.shutdown()
    server.server_close()
    thread.join(timeout=3)


def request(port, path, method='GET'):
    connection = HTTPConnection('127.0.0.1', port, timeout=3)
    connection.request(method, path)
    response = connection.getresponse()
    status, headers, body = response.status, dict(response.getheaders()), response.read()
    connection.close()
    return status, headers, body


def test_report_is_public_and_head_has_no_body(report_server):
    port, report = report_server
    for path in ['/', '/report.html', '/report.html?refresh=1']:
        status, headers, body = request(port, path)
        assert status == 200 and body == report.read_bytes()
        assert headers['Content-Type'] == 'text/html; charset=utf-8'
        assert headers['X-Content-Type-Options'] == 'nosniff'
        assert "default-src 'none'" in headers['Content-Security-Policy']
    status, headers, body = request(port, '/', 'HEAD')
    assert status == 200 and not body
    assert int(headers['Content-Length']) == report.stat().st_size


@pytest.mark.parametrize('path', ['/private.json', '/.env', '/../private.json', '/%2e%2e/private.json',
                                  '/%2e%2e%2fprivate.json', '/ssvep/', '/checkpoint.pt', '/report.html/../private.json'])
def test_no_directory_listing_or_private_file_access(report_server, path):
    status, _, body = request(report_server[0], path)
    assert status == 404 and b'"private":true' not in body


def test_report_updates_are_visible_without_server_restart(report_server):
    port, report = report_server
    report.write_text('<title>Updated</title>')
    assert request(port, '/')[2] == report.read_bytes()


def test_report_server_does_not_accept_writes(report_server):
    assert request(report_server[0], '/report.html', 'POST')[0] == 501
