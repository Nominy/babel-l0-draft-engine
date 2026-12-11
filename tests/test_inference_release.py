import pytest
from l0_draft_engine.inference_release import RELEASE_HEADERS, RELEASE_ID
from l0_draft_engine.release_middleware import InferenceReleaseMiddleware


@pytest.mark.asyncio
async def test_outdated_client_rejected_before_body_is_read():
    async def forbidden_receive():
        raise AssertionError("outdated upload body was read")

    async def forbidden_app(*_args):
        raise AssertionError("outdated client reached inference")

    messages = []
    async def send(message):
        messages.append(message)

    scope = {"type": "http", "method": "POST", "path": "/v1/transcribe", "headers": []}
    await InferenceReleaseMiddleware(forbidden_app, True)(scope, forbidden_receive, send)
    assert messages[0]["status"] == 426
    assert RELEASE_ID.encode() in messages[1]["body"]


@pytest.mark.asyncio
async def test_current_client_and_cors_preflight_preserve_streaming():
    calls = []
    async def app(scope, receive, send):
        calls.append((scope, receive, send))

    middleware = InferenceReleaseMiddleware(app, True)
    current = {"type": "http", "method": "POST", "path": "/v1/transcribe",
               "headers": [(key.lower().encode(), value.encode()) for key, value in RELEASE_HEADERS.items()]}
    await middleware(current, None, None)
    preflight = {**current, "method": "OPTIONS", "headers": []}
    await middleware(preflight, None, None)
    assert calls == [(current, None, None), (preflight, None, None)]
