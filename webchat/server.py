"""Loopback HTTP server for Local DeepSeek WebChat."""

import argparse
from collections import deque
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import select
import socket
import sqlite3
import sys
import threading
from urllib.parse import parse_qs, urlsplit
import uuid

from omlx_client import GenerationCancelled, OMLXClient, OMLXError, RequestCancellation
from orchestrator import DEFAULT_MAIN_MODEL, DEFAULT_SEARCH_ROUNDS, DEFAULT_SUMMARIZER_MODEL, run_turn
from storage import ChatNotFound, ChatStorage, TranscriptConflict
from web_search import search_provider


ROOT = Path(__file__).resolve().parent
DEFAULT_OMLX_URL = "http://127.0.0.1:18100"
MAX_BODY_SIZE = 1_048_576
LOGGER = logging.getLogger(__name__)


class RequestError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class GenerationJob:
    def __init__(self, lock, chat_id, message, settings, check_client):
        self.id = uuid.uuid4().hex
        self.chat_id = chat_id
        self.message = message
        self.settings = settings
        self.check_client = check_client
        self.cond = threading.Condition(lock)
        self.cancellation = RequestCancellation()
        self.status = "queued"
        self.finished = False
        self.events = []

    def emit(self, name, payload):
        with self.cond:
            self.events.append((len(self.events) + 1, name, payload))
            self.cond.notify_all()


class JobManager:
    def __init__(self, server, *, completed_limit=32):
        self.server = server
        self.completed_limit = completed_limit
        self._lock = threading.RLock()
        self._ready = threading.Condition(self._lock)
        self._jobs = {}
        self._queued = deque()
        self._completed = deque()

    def start(self, chat_id, message, settings, *, check_client=None):
        with self._ready:
            job = GenerationJob(self._lock, chat_id, message, settings, check_client)
            self._jobs[job.id] = job
            job.emit("start", {"chat_id": chat_id, "message": message, "settings": settings})
            if self._queued or self.server.inference_lock.locked():
                job.emit("phase", {"phase": "queued"})
            self._queued.append(job)
            threading.Thread(target=self._run, args=(job,), daemon=True).start()
            return job

    def get(self, job_id):
        with self._lock:
            return self._jobs.get(job_id)

    def active(self, chat_id):
        with self._lock:
            return self._active_info(chat_id)

    def _active_info(self, chat_id):
        for job in self._jobs.values():
            if job.chat_id == chat_id and not job.finished:
                return {"active_job_id": job.id, "status": job.status, "last_seq": len(job.events)}
        return {"active_job_id": None, "status": None, "last_seq": 0}

    def chat(self, chat_id):
        # Read the saved turns and the active job together with respect to job completion.
        with self._lock:
            chat = self.server.storage.get_chat(chat_id)
            chat["active_job_id"] = self._active_info(chat_id)["active_job_id"]
            return chat

    def chats(self):
        with self._lock:
            chats = self.server.storage.list_chats()
            for chat in chats:
                chat["active_job_id"] = self._active_info(chat["id"])["active_job_id"]
            return chats

    def cancel(self, job):
        with self._ready:
            if job.finished:
                return "cancelled"
            job.cancellation.cancel()
            if job.status == "queued":
                self._queued.remove(job)
                self._finish(job, "cancelled", {})
                self._ready.notify_all()
                return "cancelled"
            return "cancelling"

    def _finish(self, job, name, payload):
        with self._lock:
            job.finished = True
            job.status = name
            job.check_client = None
            job.emit(name, payload)
            self._completed.append(job.id)
            if len(self._completed) > self.completed_limit:
                del self._jobs[self._completed.popleft()]

    def _run(self, job):
        inference_lock = self.server.inference_lock
        with self._ready:
            while not job.finished:
                if self._queued[0] is job and inference_lock.acquire(blocking=False):
                    self._queued.popleft()
                    job.status = "running"
                    break
                self._ready.wait(timeout=0.1)
            else:
                return
        try:
            self._generate(job)
        except GenerationCancelled:
            self._finish(job, "cancelled", {})
        except (OMLXError, ChatNotFound, TranscriptConflict) as exc:
            message = "Chat was deleted during generation." if isinstance(exc, ChatNotFound) else str(exc)
            self._fail(job, message, exc)
        except Exception as exc:
            self._fail(job, "Generation failed. Check the WebChat server log.", exc)
        finally:
            with self._ready:
                inference_lock.release()
                self._ready.notify_all()

    def _fail(self, job, message, exc):
        with self._lock:
            if job.cancellation.event.is_set():
                LOGGER.error("Generation cleanup failed for job %s: %s", job.id, exc)
                self._finish(job, "cancelled", {})
            else:
                LOGGER.error("Generation failed for job %s: %s", job.id, exc)
                self._finish(job, "error", {"message": message})

    def _generate(self, job):
        previous = self.server.storage.get_messages(job.chat_id)
        transcript = [*previous, {"role": "user", "content": job.message}]
        reasoning, content, sources, briefs = [], [], [], []
        with closing(run_turn(self.server.client, transcript, cancellation=job.cancellation, **job.settings)) as stream:
            for event in stream:
                job.cancellation.check()
                kind = event["event"]
                if kind == "reasoning":
                    reasoning.append(event["text"])
                elif kind == "content":
                    content.append(event["text"])
                elif kind == "search_results":
                    sources.append(event)
                elif kind == "compressed_brief":
                    briefs.append(event)
                elif kind == "done":
                    with job.cond:
                        job.cancellation.check()
                        if job.check_client is not None:
                            try:
                                job.check_client()
                            except OSError as exc:
                                raise GenerationCancelled from exc
                        self.server.storage.save_turn(job.chat_id, previous, event["messages"], {
                            "user_content": job.message, "assistant_content": "".join(content),
                            "reasoning": "".join(reasoning), "search_results": sources,
                            "compressed_briefs": briefs, "telemetry": event["telemetry"], "settings": job.settings,
                        })
                        self._finish(job, "done", {"telemetry": event["telemetry"], "chat_id": job.chat_id})
                    return
                job.emit(kind, {key: value for key, value in event.items() if key != "event"})
        raise OMLXError("Generation ended before an assistant reply could be saved.")


class ChunkedSSE:
    def __init__(self, handler):
        self.handler = handler

    def start(self):
        handler = self.handler
        handler.close_connection = True
        handler.connection.settimeout(30)
        handler.send_response(200)
        for key, value in {
            "Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache",
            "Transfer-Encoding": "chunked", "X-Accel-Buffering": "no", "Connection": "close",
        }.items():
            handler.send_header(key, value)
        handler.end_headers()

    def write(self, data):
        self.handler.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.handler.wfile.flush()

    def event(self, seq, kind, payload):
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        prefix = f"id: {seq}\n" if seq is not None else ""
        self.write(f"{prefix}event: {kind}\ndata: {data}\n\n".encode())

    def finish(self):
        self.handler.wfile.write(b"0\r\n\r\n")
        self.handler.wfile.flush()


class WebChatServer(ThreadingHTTPServer):
    def __init__(
        self, address, *, client=None, db_path=ROOT / "webchat.sqlite3",
        main_model=None, summarizer_model=None, keepalive_interval=5.0,
    ):
        self.client = client if client is not None else OMLXClient(os.environ.get("OMLX_BASE_URL", DEFAULT_OMLX_URL))
        self.storage = ChatStorage(db_path)
        self.main_model = main_model if main_model is not None else os.environ.get(
            "WEBCHAT_MAIN_MODEL", DEFAULT_MAIN_MODEL,
        )
        self.summarizer_model = summarizer_model if summarizer_model is not None else os.environ.get(
            "WEBCHAT_SUMMARIZER_MODEL", DEFAULT_SUMMARIZER_MODEL,
        )
        self.inference_lock = threading.Lock()
        self.jobs = JobManager(self)
        self.keepalive_interval = keepalive_interval
        super().__init__(address, WebChatHandler)

    def config(self):
        return {
            "main_model": self.main_model, "summarizer_model": self.summarizer_model,
            "omlx_url": self.client.base_url, "search_provider": search_provider(),
            "web_search": False, "max_search_rounds": DEFAULT_SEARCH_ROUNDS,
        }


class WebChatHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _respond(self, status, body, content_type, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, status=200):
        self._respond(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _read_json(self, *, optional=False):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            self.close_connection = True
            raise RequestError("Invalid content length.") from exc
        if length == 0 and optional:
            return {}
        if length <= 0 or length > MAX_BODY_SIZE:
            self.close_connection = True
            raise RequestError("Expected a JSON request body within 1 MiB.", 413 if length > MAX_BODY_SIZE else 400)
        if self.headers.get_content_type() != "application/json":
            self.close_connection = True
            raise RequestError("Expected application/json.", 415)
        try:
            payload = json.loads(self.rfile.read(length))
        except ValueError as exc:
            raise RequestError("Invalid JSON request body.") from exc
        if not isinstance(payload, dict):
            raise RequestError("Expected a JSON object.")
        return payload

    def _check_origin(self):
        origin = self.headers.get("Origin")
        if origin is not None and origin != "http://" + self.headers.get("Host", ""):
            self.close_connection = True
            raise RequestError("Only same-origin requests are accepted.", 403)

    def _dispatch(self, method):
        try:
            if method != "GET":
                self._check_origin()
            target = urlsplit(self.path)
            path = target.path
            if method == "GET" and path == "/":
                self._respond(
                    200, (ROOT / "static" / "index.html").read_bytes(), "text/html; charset=utf-8",
                    {"Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; "
                     "style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'"},
                )
            elif method == "GET" and path == "/api/health":
                self._json({"status": "ok", "omlx_url": self.server.client.base_url})
            elif method == "GET" and path == "/api/config":
                self._json(self.server.config())
            elif method == "GET" and path == "/api/models":
                try:
                    models = self.server.client.list_models_status()
                except OMLXError as exc:
                    self._json({"status": "offline", "models": [], "error": str(exc)}, 503)
                else:
                    self._json({"status": "ok", "models": models})
            elif path == "/api/chats" and method == "GET":
                self._json({"chats": self.server.jobs.chats()})
            elif path == "/api/chats" and method == "POST":
                data = self._read_json(optional=True)
                title = data.get("title", "New chat")
                if not isinstance(title, str):
                    raise RequestError("title must be text.")
                self._json(self.server.storage.create_chat(title.strip()[:72] or "New chat"), 201)
            elif path.startswith("/api/chats/") and method in ("GET", "DELETE"):
                chat_id, _, action = path.removeprefix("/api/chats/").partition("/")
                if method == "GET" and action == "active_job":
                    self._json(self.server.jobs.active(chat_id))
                elif action:
                    raise RequestError("Route not found.", 404)
                elif method == "GET":
                    self._json(self.server.jobs.chat(chat_id))
                else:
                    self.server.storage.delete_chat(chat_id)
                    self._json({"status": "ok"})
            elif method == "POST" and path == "/api/chat/start":
                job = self._start_job(self._read_json())
                self._json({"job_id": job.id, "chat_id": job.chat_id, "status": "queued"}, 202)
            elif method == "POST" and path == "/api/chat/stream":
                self._stream_job(self._start_job(self._read_json(), legacy=True), legacy=True)
            elif path.startswith("/api/chat/jobs/"):
                job_id, _, action = path.removeprefix("/api/chat/jobs/").partition("/")
                self._job_route(method, job_id, action, target.query)
            else:
                self.close_connection = method != "GET"
                self._json({"error": "Route not found."}, 404)
        except RequestError as exc:
            self._json({"error": str(exc)}, exc.status)
        except ChatNotFound:
            self._json({"error": "Chat not found."}, 404)
        except sqlite3.Error as exc:
            self.log_error("SQLite error: %s", exc)
            self._json({"error": "Chat storage is unavailable."}, 500)
        except OSError as exc:
            if not isinstance(exc, (BrokenPipeError, ConnectionResetError)):
                self.log_error("HTTP error: %s", exc)
                self.close_connection = True

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_DELETE(self):
        self._dispatch("DELETE")

    def _check_client(self):
        readable, _, _ = select.select([self.connection], [], [], 0)
        if readable and not self.connection.recv(1, socket.MSG_PEEK):
            raise BrokenPipeError("The streaming client disconnected.")

    def _start_job(self, data, *, legacy=False):
        chat_id = data.get("chat_id")
        message = data.get("message")
        if (legacy or "chat_id" in data) and (not isinstance(chat_id, str) or not chat_id):
            raise RequestError("A chat_id is required.")
        if not isinstance(message, str) or not message.strip():
            raise RequestError("A non-empty message is required.")
        defaults = self.server.config()
        settings = {key: data.get(key, defaults[key]) for key in
                    ("main_model", "summarizer_model", "web_search", "max_search_rounds")}
        if not isinstance(settings["main_model"], str) or not settings["main_model"].strip():
            raise RequestError("main_model must be non-empty text.")
        if settings["summarizer_model"] is not None and not isinstance(settings["summarizer_model"], str):
            raise RequestError("summarizer_model must be text or null.")
        if type(settings["web_search"]) is not bool:
            raise RequestError("web_search must be a boolean.")
        rounds = settings["max_search_rounds"]
        if type(rounds) is not int or rounds < 0:
            raise RequestError("max_search_rounds must be a non-negative integer.")
        if "temperature" in data:
            temperature = data["temperature"]
            if type(temperature) not in (int, float) or not 0 <= temperature <= sys.float_info.max:
                raise RequestError("temperature must be a finite non-negative number.")
            settings["temperature"] = temperature
        if "max_tokens" in data:
            max_tokens = data["max_tokens"]
            if type(max_tokens) is not int or max_tokens <= 0:
                raise RequestError("max_tokens must be a positive integer.")
            settings["max_tokens"] = max_tokens
        if chat_id is None:
            chat_id = self.server.storage.create_chat()["id"]
        else:
            self.server.storage.get_messages(chat_id)
        return self.server.jobs.start(chat_id, message, settings, check_client=self._check_client if legacy else None)

    def _job_route(self, method, job_id, action, query):
        if (method, action) not in (("GET", "events"), ("POST", "cancel")):
            raise RequestError("Route not found.", 404)
        job = self.server.jobs.get(job_id)
        if job is None:
            if method == "POST":
                self.close_connection = True
            raise RequestError("Job not found.", 404)
        if action == "cancel":
            self._read_json(optional=True)
            status = self.server.jobs.cancel(job)
            self._json({"status": status, "job_id": job.id})
        else:
            values = parse_qs(query, keep_blank_values=True).get("after", ["0"])
            try:
                (value,) = values
                after = int(value)
                if after < 0:
                    raise ValueError
            except ValueError as exc:
                raise RequestError("after must be a non-negative integer.") from exc
            self._stream_job(job, after=after)

    def _stream_job(self, job, *, after=0, legacy=False):
        writer = ChunkedSSE(self)
        try:
            writer.start()
            while True:
                with job.cond:
                    ready = job.cond.wait_for(
                        lambda: len(job.events) > after or job.finished,
                        timeout=self.server.keepalive_interval,
                    )
                    pending = job.events[after:] if ready else ()
                    finished = job.finished
                if legacy:
                    self._check_client()
                for seq, kind, payload in pending:
                    after = seq
                    if not legacy or kind != "start":
                        writer.event(None if legacy else seq, kind, payload)
                if finished:
                    writer.finish()
                    return
                if not ready:
                    writer.write(b": keepalive\n\n")
        except OSError:
            if legacy:
                self.server.jobs.cancel(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("WEBCHAT_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=os.environ.get("WEBCHAT_PORT", "8088"))
    parser.add_argument("--omlx-url", default=os.environ.get("OMLX_BASE_URL", DEFAULT_OMLX_URL))
    parser.add_argument("--main-model", default=os.environ.get("WEBCHAT_MAIN_MODEL", DEFAULT_MAIN_MODEL))
    parser.add_argument("--summarizer-model", default=os.environ.get("WEBCHAT_SUMMARIZER_MODEL", DEFAULT_SUMMARIZER_MODEL))
    parser.add_argument("--db-path", type=Path, default=ROOT / "webchat.sqlite3")
    args = parser.parse_args()
    client = OMLXClient(args.omlx_url)
    with WebChatServer(
        (args.host, args.port), client=client, db_path=args.db_path,
        main_model=args.main_model, summarizer_model=args.summarizer_model,
    ) as server:
        print(f"WebChat is listening on http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
