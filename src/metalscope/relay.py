"""An engine's answer relayed to the client as it arrives (``relay``, ``RelayResponse``), and metalscope's own refusal
in the OpenAI error shape (``refuse``): what every proxied request goes through (hosted/proxy.py), and the edit at
one token (edit.py) on any engine.
"""

from __future__ import annotations

import logging

import anyio
from starlette.responses import JSONResponse, Response, StreamingResponse

log = logging.getLogger("metalscope")

HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "content-length", "content-encoding", "host"}


def refuse(status: int, why: str) -> JSONResponse:
    """An OpenAI error body, as oMLX's."""
    return JSONResponse({"error": {"message": why, "type": "metalscope"}}, status_code=status)


class RelayResponse(StreamingResponse):
    """An engine's response passed through as it arrives (``upstream``: an httpx response, or omlx/edit.py's
    in-process one; ``convert``: rewritten on the way, an async generator of the raw chunks). Whatever ends it (the
    end of the stream, the client leaving, a cancelled task), the upstream is closed and ``on_done(served_ok)`` runs
    exactly once: a traced request is then saved and its files removed."""

    def __init__(self, upstream, on_done, on_chunk=None, convert=None, **kw):
        self._upstream, self._on_done, self._on_chunk, self._ok = upstream, on_done, on_chunk, False
        super().__init__(self._body(convert), **kw)

    async def _raw(self):
        async for chunk in self._upstream.aiter_raw():
            if self._on_chunk is not None:
                self._on_chunk(chunk)
            yield chunk

    async def _body(self, convert):
        async for chunk in (convert(self._raw()) if convert is not None else self._raw()):
            yield chunk
        self._ok = self._upstream.status_code < 400

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self._upstream.aclose()
                except Exception:
                    log.exception("metalscope: closing the engine's response failed")
            if self._on_done is not None:
                done, self._on_done = self._on_done, None
                done(self._ok)


def relay(upstream, on_done=None, on_chunk=None) -> Response:
    """An engine's answer as the client's response (``on_done(False)`` at once when it is a refusal of ours)."""
    if isinstance(upstream, Response):
        if on_done:
            on_done(False)
        return upstream
    out_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in HOP_HEADERS}
    return RelayResponse(upstream, on_done, on_chunk, status_code=upstream.status_code, headers=out_headers,
                         media_type=upstream.headers.get("content-type"))
