import json
import threading
import urllib.error
import urllib.request

import pytest

from src.api.deadline_api import serve


@pytest.fixture(scope="module")
def base():
    server = serve(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def post(base, body):
    req = urllib.request.Request(base + "/deadline", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_assignment_example_over_http_matches_the_function(base):
    status, out = post(base, {"rule_id": "1005.11(c)(1)", "notice_date": "2026-03-02"})
    assert status == 200
    assert out["headline"]["due_date"] == "2026-03-16"
    assert out["headline"]["weekend_days_skipped"] == 4


def test_new_account_flag_changes_the_days(base):
    _, out = post(base, {"rule_id": "1005.11(c)(1)", "notice_date": "2026-03-02", "new_account": True})
    assert out["headline"]["days"] == 20


@pytest.mark.parametrize("body", [
    {"rule_id": "9999.99", "notice_date": "2026-03-02"},
    {"rule_id": "1005.11(c)(1)", "notice_date": "not a date"},
    {"rule_id": "1005.11(c)(1)"},
    {"rule_id": "1005.11(c)(1)", "notice_date": "2026-03-02", "new_account": "yes"},
    {"rule_id": "1005.11(c)(1)", "notice_date": "2026-03-02", "extra": 1},
])
def test_bad_input_is_a_400_with_a_message(base, body):
    status, out = post(base, body)
    assert status == 400 and out["error"]


def test_spec_is_served_and_lists_the_operation(base):
    with urllib.request.urlopen(base + "/openapi.json") as r:
        spec = json.load(r)
    assert spec["paths"]["/deadline"]["post"]["operationId"] == "calculateDeadlines"
