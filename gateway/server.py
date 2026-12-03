"""Opt-in single-engine admission gateway. Run one ASGI worker only."""
import asyncio
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import time
from urllib.parse import urlsplit
from uuid import uuid4

import anyio
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

from .policy import choose_waiting, output_budget, check_context, parse_metrics, is_idle
from .telemetry import GpuSampler
from .capabilities import discover
from .session_metrics import ResponseObserver, SessionLedger, Usage


@dataclass
class Job:
    id: str = field(default_factory=lambda: uuid4().hex)
    created: float = field(default_factory=time.monotonic)
    state: str = "receiving"
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    session: str = ""
    body_bytes: int = 0
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    overtakes: int = 0
    usage: Usage | None = None
    telemetry_incomplete: bool = False
    queued: float | None = None
    started: float | None = None
    finished: float | None = None
    status: int | None = None

    def view(self):
        now = time.monotonic()
        return {"id": self.id, "state": self.state, "session": self.session,
                "body_bytes": self.body_bytes, "status": self.status,
                "prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens,
                "overtakes": self.overtakes,
                "actual_prompt_tokens": self.usage.prompt if self.usage else None,
                "completion_tokens": self.usage.completion if self.usage else None,
                "cached_tokens": self.usage.cached if self.usage else None,
                "telemetry_incomplete": self.telemetry_incomplete,
                "age_s": round((self.finished or now) - self.created, 3),
                "queue_s": round((self.started or self.finished or now) - self.queued, 3)
                if self.queued is not None else None}


class Board:
    """All mutations synchronous on a single asyncio event loop."""
    def __init__(self, capacity=4, history=100, *, policy="fifo", window=3,
                 max_overtakes=1, max_wait=15, session_limit=0):
        if (capacity < 1 or history < 1 or policy not in ("fifo", "affinity")
                or window < 1 or max_overtakes < 0 or not math.isfinite(max_wait)
                or max_wait < 0 or session_limit < 0):
            raise ValueError("invalid queue configuration")
        self.policy, self.window = policy, window
        self.max_overtakes, self.max_wait = max_overtakes, max_wait
        self.session_limit = session_limit
        self.last_session = ""
        self.affinity_dispatches = 0
        self.capacity = capacity
        self.live = {}
        self.waiting = deque()
        self.history = deque(maxlen=history)
        self.sessions = SessionLedger()
        self.active = None

    def reserve(self, session=""):
        if len(self.live) >= self.capacity:
            return None
        if session and self.session_limit and sum(j.session == session for j in self.live.values()) >= self.session_limit:
            return None
        job = Job(session=session)
        self.live[job.id] = job
        return job

    def enqueue(self, job):
        if job.state != "receiving":
            raise RuntimeError("job is not receiving")
        job.state, job.queued = "queued", time.monotonic()
        self.waiting.append(job.id)
        self.dispatch()

    def dispatch(self):
        while self.active is None and self.waiting:
            candidates = [self.live[ident] for ident in self.waiting]
            index = choose_waiting(candidates, self.last_session, time.monotonic(),
                window=self.window if self.policy == "affinity" else 1,
                max_overtakes=self.max_overtakes, max_wait=self.max_wait)
            if index:
                self.affinity_dispatches += 1
                for older in candidates[:index]:
                    older.overtakes += 1
            job = candidates[index]
            self.waiting.remove(job.id)
            if job is not None and job.state == "queued":
                self.active = job.id
                job.state, job.started = "dispatching", time.monotonic()
                job.ready.set()

    def finish(self, job, state, status=None):
        if self.live.pop(job.id, None) is None:
            return
        job.state, job.status, job.finished = state, status, time.monotonic()
        job.ready.set()
        self.history.append(job.view())
        self.sessions.record(job.session, job.usage, state == "completed")
        if self.active == job.id:
            self.active = None
            self.last_session = job.session if state == "completed" else ""
        else:
            # Remove cancelled IDs immediately: a long active job must not allow
            # an unbounded stale-ID queue as clients repeatedly cancel.
            try:
                self.waiting.remove(job.id)
            except ValueError:
                pass
        self.dispatch()

    def cancel(self, ident):
        job = self.live.get(ident)
        if job is None or job.state != "queued":
            return False
        # Keep the capacity reservation until the handler drops its request body.
        self.waiting.remove(job.id)
        job.state = "cancelled"
        job.ready.set()
        return True

    def snapshot(self):
        return {"capacity": self.capacity, "active": self.active,
                "policy": self.policy, "affinity_dispatches": self.affinity_dispatches,
                "live_body_bytes": sum(j.body_bytes for j in self.live.values()),
                "jobs": [job.view() for job in self.live.values()] + list(reversed(self.history))}


async def connected_wait(request, task, timeout):
    """Wait for a task while checking downstream disconnect and a real deadline."""
    deadline = time.monotonic() + timeout
    while True:
        if await request.is_disconnected():
            raise HTTPException(499, "client disconnected")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        done, _ = await asyncio.wait({task}, timeout=min(remaining, 0.2))
        if done:
            return task.result()


def validate_chat(data):
    if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
        raise HTTPException(400, "messages array required")
    # Only local text and inline images on this gateway. Backend still validates
    # exact token count, template, image geometry and requested output budget.
    for message in data["messages"]:
        if not isinstance(message, dict):
            raise HTTPException(400, "invalid message")
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict) or part.get("type") not in ("text", "image_url"):
                    raise HTTPException(400, "only text and inline images supported")
                if part["type"] == "image_url":
                    image = part.get("image_url")
                    url = image.get("url") if isinstance(image, dict) else None
                    if not isinstance(url, str) or not url.startswith(("data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,")):
                        raise HTTPException(400, "remote or unsupported media rejected")
    if data.get("n", 1) != 1:
        raise HTTPException(400, "single completion only")


class RelayResponse(StreamingResponse):
    def __init__(self, iterator, *, cleanup, **kwargs):
        super().__init__(iterator, **kwargs)
        self.cleanup = cleanup

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Starlette may leave the iterator suspended if downstream send
            # fails. Close upstream before releasing the admission permit.
            with anyio.CancelScope(shield=True):
                await self.cleanup()


def create_app(backend, gateway_key, backend_key, *, capacity=4, max_body=8*1024*1024,
               queue_timeout=300, transport=None, policy="fifo", affinity_window=3,
               max_overtakes=1, affinity_max_wait=15, session_limit=0,
               preflight=False, max_context=196608, lookahead=8,
               idle_timeout=0, gpu_telemetry=False):
    parsed = urlsplit(backend)
    if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "::1")
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment
            or parsed.username or parsed.password):
        raise ValueError("backend must be a loopback HTTP origin")
    if (not gateway_key or not backend_key or max_body < 1 or not math.isfinite(queue_timeout)
            or queue_timeout <= 0 or max_context < 1 or lookahead < 0
            or not math.isfinite(idle_timeout) or idle_timeout < 0):
        raise ValueError("keys and valid limits required")
    board = Board(capacity, policy=policy, window=affinity_window,
                  max_overtakes=max_overtakes, max_wait=affinity_max_wait, session_limit=session_limit)

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(base_url=backend, trust_env=False,
                timeout=httpx.Timeout(1800, connect=5, pool=5),
                headers={"Authorization": "Bearer " + backend_key}, transport=transport) as client:
            app.state.client = client
            yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.board = board
    gpu_sampler = GpuSampler() if gpu_telemetry else None

    def auth(request):
        if not hmac.compare_digest(request.headers.get("authorization", "").encode(),
                                   ("Bearer " + gateway_key).encode()):
            raise HTTPException(401, "authentication required")

    @app.get("/")
    async def ui():
        # Public shell contains no queue data; API calls require a key.
        return FileResponse(Path(__file__).with_name("board.html"), headers={"Cache-Control": "no-store"})

    @app.get("/admin/queue")
    async def queue(request: Request):
        auth(request)
        return board.snapshot()

    @app.get("/admin/sessions")
    async def sessions(request: Request):
        auth(request)
        return board.sessions.snapshot()

    @app.delete("/admin/queue/{ident}")
    async def cancel(ident: str, request: Request):
        auth(request)
        if not board.cancel(ident):
            raise HTTPException(409, "job is not queued")
        return {"cancelled": True}

    @app.get("/health")
    async def health(request: Request):
        auth(request)
        try:
            response = await app.state.client.get("/health", timeout=3)
            if response.status_code != 200:
                raise HTTPException(503, "engine unavailable")
        except httpx.HTTPError:
            raise HTTPException(503, "engine unavailable") from None
        return {"ready": True}

    @app.get("/admin/engine")
    async def engine(request: Request):
        auth(request)
        try:
            response = await app.state.client.get("/metrics", timeout=3)
            response.raise_for_status()
            return {"metrics": parse_metrics(response.text)}
        except (httpx.HTTPError, ValueError):
            raise HTTPException(503, "engine metrics unavailable") from None

    @app.get("/admin/capabilities")
    async def capabilities(request: Request):
        auth(request)
        return (await discover(app.state.client)).snapshot()

    @app.get("/admin/gpu")
    async def gpu(request: Request):
        auth(request)
        if gpu_sampler is None:
            return {"available": False, "reason": "GPU telemetry disabled", "gpus": []}
        return await gpu_sampler.sample()

    @app.get("/v1/models")
    async def models(request: Request):
        auth(request)
        try:
            response = await app.state.client.get("/v1/models", timeout=10)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError):
            raise HTTPException(502, "engine unavailable") from None

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        auth(request)
        if request.headers.get("content-encoding", "identity").lower() != "identity":
            raise HTTPException(415, "compressed request bodies not supported")
        session = request.headers.get("x-ampere-session", "")
        if len(session) > 256:
            raise HTTPException(400, "session identifier too long")
        session = hmac.new(gateway_key.encode(), session.encode(), hashlib.sha256).hexdigest()[:16] if session else ""
        job = board.reserve(session)
        if job is None:
            raise HTTPException(503, "admission queue full", headers={"Retry-After": "5"})
        upstream = send_task = ready_task = None
        handed_off = False
        terminal = "failed"
        status = None
        try:
            raw = bytearray()
            async with asyncio.timeout(30):
                async for chunk in request.stream():
                    if len(raw) + len(chunk) > max_body:
                        raise HTTPException(413, "request too large")
                    raw.extend(chunk)
                    job.body_bytes = len(raw)
            try:
                data = json.loads(raw)
            except (ValueError, RecursionError):
                raise HTTPException(400, "invalid JSON") from None
            validate_chat(data)
            # Send original JSON bytes, never rewrite or silently truncate context.
            streaming = data.get("stream") is True
            if preflight:
                try:
                    job.output_tokens = output_budget(data)
                except ValueError as exc:
                    raise HTTPException(400, str(exc)) from None
            del data
            board.enqueue(job)
            ready_task = asyncio.create_task(job.ready.wait())
            try:
                await connected_wait(request, ready_task, queue_timeout)
            except TimeoutError:
                raise HTTPException(503, "queue deadline exceeded", headers={"Retry-After": "5"}) from None
            if job.state == "cancelled":
                raise HTTPException(409, "queued request cancelled")
            if job.state != "dispatching":
                raise HTTPException(503, "admission unavailable")
            client = app.state.client
            try:
                check = await client.get("/health", timeout=3)
                if check.status_code != 200:
                    raise HTTPException(503, "engine unavailable")
                if idle_timeout:
                    await wait_idle(client, request, idle_timeout)
                if preflight:
                    job.state = "preflight"
                    preflight_task = asyncio.create_task(render_count(client, bytes(raw), job.output_tokens,
                                                                      max_context, lookahead))
                    try:
                        job.prompt_tokens = await connected_wait(request, preflight_task, 60)
                    finally:
                        if not preflight_task.done():
                            preflight_task.cancel()
                            await asyncio.gather(preflight_task, return_exceptions=True)
                outgoing = client.build_request("POST", "/v1/chat/completions", content=bytes(raw),
                                                headers={"Content-Type": "application/json"})
                del raw
                send_task = asyncio.create_task(client.send(outgoing, stream=True))
                upstream = await connected_wait(request, send_task, 1800)
            except (httpx.HTTPError, TimeoutError):
                raise HTTPException(502, "engine request failed") from None
            status = upstream.status_code
            job.state = "running"
            job.status = status

            state = "cancelled"

            async def close():
                try:
                    await upstream.aclose()
                finally:
                    board.finish(job, state, status)

            async def relay():
                nonlocal state
                # Board completion means transport completed, not model correctness.
                observer = ResponseObserver(streaming)
                try:
                    async for chunk in upstream.aiter_bytes():
                        observer.feed(chunk)
                        yield chunk
                    job.usage = observer.finish()
                    job.telemetry_incomplete = observer.incomplete
                    state = "completed" if status < 400 and not observer.error and (not streaming or observer.done) else "failed"
                except httpx.HTTPError:
                    state = "failed"
                    raise

            response = RelayResponse(relay(), status_code=status,
                headers={"Content-Type": upstream.headers.get("Content-Type", "application/json"),
                         "X-Ampere-Request": job.id, "Cache-Control": "no-store"},
                cleanup=close)
            handed_off = True
            return response
        except HTTPException as exc:
            status = exc.status_code
            terminal = "cancelled" if status in (409, 499) else "rejected" if status < 500 or status == 503 else "failed"
            raise
        except TimeoutError:
            status, terminal = 408, "rejected"
            raise HTTPException(408, "body deadline exceeded") from None
        except asyncio.CancelledError:
            terminal = "cancelled"
            raise
        finally:
            if ready_task is not None and not ready_task.done():
                ready_task.cancel()
                await asyncio.gather(ready_task, return_exceptions=True)
            if not handed_off:
                try:
                    if send_task is not None:
                        if not send_task.done():
                            send_task.cancel()
                        result = await asyncio.gather(send_task, return_exceptions=True)
                        if upstream is None and isinstance(result[0], httpx.Response):
                            upstream = result[0]
                    if upstream is not None:
                        await upstream.aclose()
                finally:
                    board.finish(job, terminal, status)

    return app


async def wait_idle(client, request, timeout):
    """Opt-in drain guard: require two consecutive zero samples, not free VRAM."""
    deadline = time.monotonic() + timeout
    zeros = 0
    while time.monotonic() < deadline:
        if await request.is_disconnected():
            raise HTTPException(499, "client disconnected")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            response = await client.get("/metrics", timeout=min(remaining, 3))
            response.raise_for_status()
            zeros = zeros + 1 if is_idle(parse_metrics(response.text)) else 0
            if zeros >= 2:
                return
        except httpx.HTTPError:
            zeros = 0
        await asyncio.sleep(min(0.25, max(0, deadline - time.monotonic())))
    raise HTTPException(503, "engine drain not confirmed", headers={"Retry-After": "5"})


async def render_count(client, raw, output, context, lookahead):
    """Opt-in exact-template preflight. Bound the returned serialized features."""
    try:
        async with client.stream("POST", "/v1/chat/completions/render", content=raw,
                                 headers={"Content-Type": "application/json"}, timeout=60) as response:
            if response.status_code in (400, 413, 422):
                raise HTTPException(400, "renderer rejected request")
            if response.status_code != 200:
                raise HTTPException(503, "renderer unavailable; check enable-scale-out")
            body = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=65536):
                if len(body) + len(chunk) > 32*1024*1024:
                    raise HTTPException(413, "rendered features exceed preflight limit")
                body.extend(chunk)
        try:
            return check_context(json.loads(body), output, context, lookahead)
        except OverflowError as exc:
            raise HTTPException(400, str(exc)) from None
        except (ValueError, RecursionError):
            raise HTTPException(503, "invalid renderer response") from None
    except httpx.HTTPError:
        raise HTTPException(503, "renderer unavailable") from None


def from_env():
    return create_app(os.getenv("AMPERE_BACKEND", "http://127.0.0.1:18020"),
                      os.environ["AMPERE_GATEWAY_KEY"], os.environ["VLLM_API_KEY"],
                      capacity=int(os.getenv("AMPERE_CAPACITY", "4")),
                      max_body=int(os.getenv("AMPERE_MAX_BODY", str(8*1024*1024))),
                      queue_timeout=float(os.getenv("AMPERE_QUEUE_TIMEOUT", "300")),
                      policy=os.getenv("AMPERE_POLICY", "fifo"),
                      affinity_window=int(os.getenv("AMPERE_AFFINITY_WINDOW", "3")),
                      max_overtakes=int(os.getenv("AMPERE_MAX_OVERTAKES", "1")),
                      affinity_max_wait=float(os.getenv("AMPERE_AFFINITY_MAX_WAIT", "15")),
                      session_limit=int(os.getenv("AMPERE_SESSION_LIMIT", "0")),
                      preflight=os.getenv("AMPERE_PREFLIGHT", "0") == "1",
                      max_context=int(os.getenv("AMPERE_MAX_CONTEXT", "196608")),
                      lookahead=int(os.getenv("AMPERE_LOOKAHEAD", "8")),
                      idle_timeout=float(os.getenv("AMPERE_IDLE_TIMEOUT", "0")),
                      gpu_telemetry=os.getenv("AMPERE_GPU_TELEMETRY", "0") == "1")
