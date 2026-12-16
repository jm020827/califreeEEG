"""The optional visualization route must not expose neighboring artifacts."""
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread


def test_viz_scripts_are_hashed_and_only_selected_assets_are_served(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from serve_experiment_report import ReportHandler
    report = tmp_path / 'selected.html'
    report.write_text('<script>window.example = 1;</script><script src="_nav.js"></script>')
    nav = tmp_path / '_nav.js'
    nav.write_text('window.nav = true;')
    extra = tmp_path / 'new-study.html'
    extra.write_text('<title>New study</title>')
    index = tmp_path / 'index.html'
    index.write_text('<title>Report index</title>')
    (tmp_path / 'checkpoint.pt').write_text('PRIVATE')
    server = ThreadingHTTPServer(('127.0.0.1', 0),
                                 partial(ReportHandler, report=report, navigation=nav,
                                         extra_reports=(extra,), viz_index=index))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for route in ['/', '/report.html', '/index.html', '/new-study.html', '/selected.html', '/_nav.js',
                      '/checkpoint.pt', '/%2e%2e/checkpoint.pt', '/_nav.js/../checkpoint.pt']:
            connection = HTTPConnection('127.0.0.1', server.server_port, timeout=3)
            connection.request('GET', route)
            response = connection.getresponse()
            body = response.read()
            if route == '/index.html':
                assert response.status == 200 and body == index.read_bytes()
            elif route == '/new-study.html':
                assert response.status == 200 and body == extra.read_bytes()
            elif route in ['/', '/report.html', '/selected.html']:
                assert response.status == 200 and body == report.read_bytes()
                policy = response.getheader('Content-Security-Policy')
                assert "script-src 'self' 'sha256-" in policy
                assert "script-src 'unsafe-inline'" not in policy
            elif route == '/_nav.js':
                assert response.status == 200 and body == nav.read_bytes()
                assert 'javascript' in response.getheader('Content-Type')
            else:
                assert response.status == 404 and b'PRIVATE' not in body
            connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
