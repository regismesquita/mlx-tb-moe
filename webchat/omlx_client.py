"""HTTP client for the oMLX 0.8.5 model lifecycle and chat APIs."""

from contextlib import contextmanager, suppress
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import json
import os
import socket
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPHandler, HTTPSHandler, Request, build_opener, urlopen


class OMLXError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class GenerationCancelled(Exception):
    pass


class RequestCancellation:
    """Interrupt the job's current HTTP connection, including a read before headers."""

    def __init__(self):
        self.event = threading.Event()
        self._lock = threading.Lock()
        self._socket = None

    def check(self):
        if self.event.is_set():
            raise GenerationCancelled

    def cancel(self):
        self.event.set()
        with self._lock:
            if self._socket is not None:
                # HTTPResponse may still own the descriptor through a buffered reader.
                with suppress(OSError):
                    self._socket.shutdown(socket.SHUT_RDWR)

    def track(self, sock):
        with self._lock:
            self.check()
            self._socket = sock

    def clear(self):
        with self._lock:
            self._socket = None

    def connection_type(self, base):
        cancellation = self

        class CancelableConnection(base):
            def connect(self):
                super().connect()
                cancellation.track(self.sock)

        return CancelableConnection


class _CancelableHTTPHandler(HTTPHandler, HTTPSHandler):
    def __init__(self, cancellation):
        super().__init__()
        self.http_connection = cancellation.connection_type(HTTPConnection)
        self.https_connection = cancellation.connection_type(HTTPSConnection)

    def http_open(self, request):
        return self.do_open(self.http_connection, request)

    def https_open(self, request):
        return self.do_open(self.https_connection, request)


class ThinkSplitter:
    """Split display text while buffering only a possible partial delimiter."""

    def __init__(self):
        self.inside = False
        self.pending = ""

    def feed(self, text):
        text = self.pending + text
        self.pending = ""
        while text:
            tag = "</think>" if self.inside else "<think>"
            channel = "reasoning" if self.inside else "content"
            index = text.find(tag)
            if index >= 0:
                if index:
                    yield channel, text[:index]
                self.inside = not self.inside
                text = text[index + len(tag):]
                continue
            for length in range(min(len(text), len(tag) - 1), 0, -1):
                if text.endswith(tag[:length]):
                    self.pending = text[-length:]
                    text = text[:-length]
                    break
            if text:
                yield channel, text
            break

    def finish(self):
        if self.pending:
            yield ("reasoning" if self.inside else "content"), self.pending
            self.pending = ""


def visible_content(text):
    splitter = ThinkSplitter()
    visible = [part for channel, part in splitter.feed(text) if channel == "content"]
    visible.extend(part for channel, part in splitter.finish() if channel == "content")
    return "".join(visible)


def _sse_data(response):
    fields = []
    for line in response:
        line = line.rstrip(b"\r\n")
        if not line:
            if fields:
                yield b"\n".join(fields)
                fields.clear()
        elif line.startswith(b"data:"):
            value = line[5:]
            fields.append(value[1:] if value.startswith(b" ") else value)
    if fields:
        yield b"\n".join(fields)


class OMLXClient:
    def __init__(
        self, base_url="http://127.0.0.1:18100", *, api_key=None,
        timeout=300, control_timeout=5, poll_interval=0.25,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get("OMLX_API_KEY") if api_key is None else api_key
        self.timeout = timeout
        self.control_timeout = control_timeout
        self.poll_interval = poll_interval

    @contextmanager
    def _open(self, path, *, method="GET", payload=None, stream=False, timeout=None, cancellation=None):
        headers = {"Accept": "text/event-stream" if stream else "application/json"}
        data = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
            headers["Content-Type"] = "application/json"
        request = Request(self.base_url + path, data=data, headers=headers, method=method)
        if self.api_key:
            request.add_unredirected_header("Authorization", f"Bearer {self.api_key}")
        open_request = urlopen
        if cancellation is not None:
            cancellation.check()
            open_request = build_opener(_CancelableHTTPHandler(cancellation)).open
        try:
            try:
                response = open_request(request, timeout=self.timeout if timeout is None else timeout)
            except HTTPError as exc:
                with exc:
                    raise OMLXError(f"oMLX returned HTTP {exc.code} for {method} {path}.", exc.code) from exc
            except (URLError, OSError, HTTPException) as exc:
                raise OMLXError(f"Could not reach oMLX at {self.base_url}.") from exc
            with response:
                if cancellation is not None:
                    cancellation.check()
                yield response
        except OMLXError:
            if cancellation is not None:
                cancellation.check()
            raise
        else:
            if cancellation is not None:
                cancellation.check()
        finally:
            if cancellation is not None:
                cancellation.clear()

    def _json(self, path, *, method="GET", payload=None, timeout=None, cancellation=None):
        with self._open(path, method=method, payload=payload, timeout=timeout, cancellation=cancellation) as response:
            try:
                return response.status, json.load(response)
            except (ValueError, OSError, HTTPException) as exc:
                raise OMLXError(f"oMLX returned an unreadable response for {method} {path}.") from exc

    def list_models_status(self, *, timeout=None, cancellation=None):
        _, status = self._json(
            "/v1/models/status", timeout=self.control_timeout if timeout is None else timeout,
            cancellation=cancellation,
        )
        if not isinstance(status, dict) or not isinstance(status.get("models"), list):
            raise OMLXError("oMLX did not return a model status list.")
        return status["models"]

    def is_model_loaded(self, model_id, *, timeout=None, cancellation=None):
        return any(
            row.get("id") == model_id and row.get("loaded") is True
            for row in self.list_models_status(timeout=timeout, cancellation=cancellation)
        )

    def unload_model(self, model_id, *, cancellation=None):
        path = f"/v1/models/{quote(model_id, safe='')}/unload"
        deadline = time.monotonic() + self.timeout
        try:
            status, _ = self._json(path, method="POST", cancellation=cancellation)
        except OMLXError as exc:
            if exc.status == 400:
                return
            raise
        if status == 200:
            return
        if status != 202:
            raise OMLXError(f"Unexpected oMLX unload status {status} for {model_id}.", status)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise OMLXError(f"Timed out waiting for {model_id} to unload.")
            if not self.is_model_loaded(
                model_id, timeout=min(remaining, self.control_timeout), cancellation=cancellation,
            ):
                return
            self._wait_for_model(remaining, cancellation)

    def load_model(self, model_id, *, cancellation=None):
        path = f"/v1/models/{quote(model_id, safe='')}/load"
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise OMLXError(f"Timed out waiting for {model_id} to load.")
            try:
                status, _ = self._json(path, method="POST", timeout=remaining, cancellation=cancellation)
                if status == 200:
                    return
                raise OMLXError(f"Unexpected oMLX load status {status} for {model_id}.", status)
            except OMLXError as exc:
                if exc.status != 409:
                    raise
            if self.is_model_loaded(
                model_id, timeout=min(remaining, self.control_timeout), cancellation=cancellation,
            ):
                return
            self._wait_for_model(remaining, cancellation)

    def _wait_for_model(self, remaining, cancellation):
        delay = min(self.poll_interval, remaining)
        if cancellation is None:
            time.sleep(delay)
        else:
            cancellation.event.wait(delay)
            cancellation.check()

    def chat_completion(self, model, messages, *, cancellation=None, **options):
        _, response = self._json(
            "/v1/chat/completions", method="POST",
            payload={"model": model, "messages": messages, **options, "stream": False},
            cancellation=cancellation,
        )
        return response

    def stream_chat_completion(self, model, messages, *, tools=None, cancellation=None, **options):
        payload = {
            "model": model, "messages": messages, **options,
            "stream": True, "stream_options": {"include_usage": True},
        }
        if tools is not None:
            payload["tools"] = tools
        splitter = ThinkSplitter()
        raw_content = []
        calls = {}
        usage = {}
        saw_usage = False
        finished = False
        with self._open(
            "/v1/chat/completions", method="POST", payload=payload, stream=True, cancellation=cancellation,
        ) as response:
            try:
                for data in _sse_data(response):
                    if cancellation is not None:
                        cancellation.check()
                    if data.strip() == b"[DONE]":
                        finished = True
                        break
                    if not data.strip():
                        continue
                    chunk = json.loads(data)
                    if chunk.get("error"):
                        raise OMLXError("oMLX reported an error while streaming a completion.")
                    for key in ("cached_tokens", "time_to_first_token", "prompt_eval_duration"):
                        if chunk.get(key) is not None:
                            usage[key] = chunk[key]
                    if isinstance(chunk.get("usage"), dict):
                        usage.update(chunk["usage"])
                        saw_usage = True
                    for choice in chunk.get("choices") or ():
                        if choice.get("index", 0) != 0:
                            continue
                        delta = choice.get("delta") or {}
                        native = delta.get("reasoning_content")
                        alternate = delta.get("reasoning")
                        if native:
                            yield {"event": "reasoning", "text": native}
                        if alternate and alternate != native:
                            yield {"event": "reasoning", "text": alternate}
                        content = delta.get("content")
                        if content:
                            raw_content.append(content)
                            for channel, part in splitter.feed(content):
                                yield {"event": channel, "text": part}
                        for fragment in delta.get("tool_calls") or ():
                            call = calls.setdefault(fragment.get("index", 0), {
                                "id": "", "type": "function",
                                "function": {"name": "", "arguments": ""},
                            })
                            if fragment.get("id"):
                                call["id"] += fragment["id"]
                            if fragment.get("type"):
                                call["type"] = fragment["type"]
                            function = fragment.get("function") or {}
                            for key in ("name", "arguments"):
                                if function.get(key):
                                    call["function"][key] += function[key]
            except (ValueError, OSError, HTTPException) as exc:
                raise OMLXError("oMLX interrupted the completion stream.") from exc
        if not finished:
            raise OMLXError("oMLX closed the completion stream before sending [DONE].")
        for channel, part in splitter.finish():
            yield {"event": channel, "text": part}
        message = {"role": "assistant", "content": "".join(raw_content) or None}
        if calls:
            message["tool_calls"] = [calls[index] for index in sorted(calls)]
            yield {"event": "tool_calls", "tool_calls": message["tool_calls"]}
        if saw_usage or usage:
            yield {"event": "usage", "usage": usage}
        yield {"event": "done", "message": message}
