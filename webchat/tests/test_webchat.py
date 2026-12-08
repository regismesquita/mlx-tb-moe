"""Offline unit and HTTP integration tests for DeepSeek WebChat."""

from contextlib import contextmanager, ExitStack
from email.message import Message
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import select
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError
from urllib.parse import unquote
from urllib.request import Request, urlopen

from omlx_client import OMLXClient, OMLXError, ThinkSplitter, visible_content
from orchestrator import DEFAULT_MAIN_MODEL, DEFAULT_SUMMARIZER_MODEL, SYSTEM_PROMPT, WEB_SEARCH_TOOL, run_turn
from server import WebChatServer
from storage import ChatNotFound, ChatStorage, TranscriptConflict
from web_search import (
    DDG_HTML, DDG_LITE, TAVILY_URL, SearchResult, SearchResults, _fetch_page, extract_page_text,
    extractive_fallback_brief, format_search_context, parse_duckduckgo_html,
    parse_tavily_results, run_web_search,
)


MAIN = DEFAULT_MAIN_MODEL
SUMMARY = DEFAULT_SUMMARIZER_MODEL
RAW_ARGS = '{ "max_results" : 2, "query" : "Dublin \\u03b1" }'
RAW_MESSAGE = "<think>private tool planning</think>I’ll look it up."
BRIEF = "- Dublin recorded 23 visits on 10 May 2025. https://example.com/report"
HTML = """<div class="result"><a class="result__a"
 href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Freport%3Fx%3D%2520&amp;rut=xyz">
 Dublin &amp; <strong>alpha</strong></a><a class="result__snippet">Recorded <b>23</b> visits.</a></div>
 <div><a class="result__a" href="javascript:alert(1)">Unsafe</a></div>"""
LITE = """<table><tr><td><a class="result-link" href="https://example.org/lite">Lite title</a></td></tr>
 <tr><td class="result-snippet">Lite <em>snippet</em></td></tr></table>"""
TAVILY = {"results": [
    {"url": "https://example.com/report", "title": " A report ", "content": "Date:  10 May 2025.",
     "raw_content": "Unused"},
    {"url": "data:text/html,hi", "title": "Invalid"},
    {"url": "https://example.com/report", "title": "Duplicate"},
]}


def encode(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()


def key_for(messages, tools):
    return sha256(encode({"system": messages[0], "tools": tools, "prefix": messages[1:]})).hexdigest()


def expected_call(model_pass):
    return {
        "role": "assistant", "content": RAW_MESSAGE,
        "tool_calls": [{"id": f"call_{model_pass}", "type": "function",
                        "function": {"name": "web_search", "arguments": RAW_ARGS}}],
    }


def results(query, max_results=5):
    return SearchResults([
        SearchResult("Dublin report", "https://example.com/report", "23 visits on 10 May 2025.", "Fact. " * 480),
        SearchResult("Dublin archive", "https://example.org/archive", "Prior count: 18.", "Archive entry. " * 204),
    ][:max_results], "duckduckgo")


@contextmanager
def serve(server):
    with server:
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            worker.join()


class MockOMLX(ThreadingHTTPServer):
    def __init__(self):
        self.loaded = MAIN
        self.draining = 0
        self.inflight_load = {}
        self.load_attempts = {}
        self.calls = []
        self.requests = []
        self.pending_prefixes = set()
        self.ssd_prefixes = set()
        self.fail_compression = False
        self.fail_summary_load = False
        self.fail_status = False
        self.require_key = None
        self.searches_per_turn = 1
        self.gate = None
        self.prefill_delay = 0
        self.prefill_gate = None
        self.prefill_started = threading.Event()
        self.prefill_socket = None
        self.content_gate = None
        self.compression_gate = None
        self.compression_started = threading.Event()
        super().__init__(("127.0.0.1", 0), MockOMLXHandler)

    def cached(self, messages, tools):
        for size in range(len(messages), 0, -1):
            if key_for(messages[:size], tools) in self.ssd_prefixes | self.pending_prefixes:
                return min(100, size * 19)
        return 0


class MockOMLXHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, status, data):
        body = encode(data)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        if self.server.require_key and self.headers.get("Authorization") != "Bearer " + self.server.require_key:
            self.reply(401, {"error": "missing key"})
            return False
        return True

    def do_GET(self):
        if not self.authorized():
            return
        omlx = self.server
        if self.path != "/v1/models/status" or omlx.fail_status:
            self.reply(503, {"error": "unavailable"})
            return
        if omlx.draining:
            omlx.draining -= 1
            if not omlx.draining:
                omlx.ssd_prefixes.update(omlx.pending_prefixes)
                omlx.pending_prefixes.clear()
                omlx.loaded = None
        if omlx.loaded is None:
            for model, retries in list(omlx.inflight_load.items()):
                if retries <= 1:
                    omlx.loaded = model
                    del omlx.inflight_load[model]
                    break
                omlx.inflight_load[model] -= 1
        omlx.calls.append(("status", omlx.loaded))
        self.reply(200, {"models": [{"id": model, "loaded": model == omlx.loaded}
                                    for model in dict.fromkeys((MAIN, SUMMARY, omlx.loaded)) if model]})

    def do_POST(self):
        if not self.authorized():
            return
        if self.path == "/v1/chat/completions":
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                self.chat(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        _, _, _, encoded_id, action = self.path.split("/")
        model = unquote(encoded_id)
        omlx = self.server
        omlx.calls.append((action, model))
        if action == "unload":
            if omlx.loaded != model:
                self.reply(400, {"error": "not loaded"})
            elif model == MAIN:
                omlx.draining = 2
                self.reply(202, {"status": "unloading", "model_id": model})
            else:
                omlx.loaded = None
                self.reply(200, {"status": "ok", "model_id": model})
        elif (omlx.loaded and omlx.loaded != model) or (model == SUMMARY and omlx.fail_summary_load):
            self.reply(503, {"error": "only one model fits in memory"})
        elif omlx.load_attempts.get(model, 0) > 0:
            omlx.load_attempts[model] -= 1
            self.reply(409, {"error": "still loading"})
        else:
            omlx.loaded = model
            self.reply(200, {"status": "ok", "model_id": model})

    def chat(self, payload):
        omlx = self.server
        model = payload["model"]
        streamed = payload["stream"]
        omlx.calls.append(("stream" if streamed else "compress", model))
        omlx.requests.append(payload)
        if omlx.loaded != model or omlx.draining:
            self.reply(503, {"error": "model unavailable"})
            return
        if not streamed:
            if omlx.compression_gate is not None:
                omlx.compression_started.set()
                omlx.compression_gate.wait(timeout=3)
            if omlx.fail_compression:
                self.reply(500, {"error": "summarizer failed"})
            else:
                self.reply(200, {"choices": [{"message": {
                    "reasoning_content": "Private native reasoning",
                    "content": f"<think>Private inline reasoning</think>\n{BRIEF}",
                }}]})
            return
        messages = payload["messages"]
        tools = payload.get("tools")
        # Mirror real oMLX 0.8.5: tool_choice="none" mutates the rendered template header and invalidates SSD KV cache!
        cached = 0 if payload.get("tool_choice") == "none" else omlx.cached(messages, tools)
        last_user = max(i for i, message in enumerate(messages) if message["role"] == "user")
        tool_msgs = [message for message in messages[last_user + 1:] if message["role"] == "tool"]
        previous_rounds = len(tool_msgs)
        budget_reached = any(
            "[Search budget reached" in (m.get("content") or "")
            or "Search limit reached" in (m.get("content") or "")
            for m in tool_msgs
        )
        call = bool(tools and previous_rounds < omlx.searches_per_turn and not budget_reached and payload.get("tool_choice") != "none")
        usage = {"prompt_tokens": 125, "completion_tokens": 20, "time_to_first_token": 0.001,
                 "prompt_eval_duration": 0.0007}
        if call:
            usage["cached_tokens"] = cached
        else:
            usage["prompt_tokens_details"] = {"cached_tokens": cached}

        if omlx.prefill_delay:
            time.sleep(omlx.prefill_delay)
        if (gate := omlx.prefill_gate) is not None:
            omlx.prefill_socket = self.connection
            omlx.prefill_started.set()
            gate.wait(timeout=3)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if omlx.gate is not None:
            omlx.gate.wait(timeout=3)
        try:
            self.wfile.write(b": keepalive\r\n\r\n")
            self.delta(reasoning_content="native ")
            self.delta(reasoning="alternate ")
            if call:
                for part in ("<th", "ink>private tool planning</thi", "nk>I’ll ", "look it up."):
                    self.delta(content=part)
                assistant = expected_call(previous_rounds + 1)
                omlx.pending_prefixes.add(key_for([*messages, assistant], tools))
                identifier = assistant["tool_calls"][0]["id"]
                self.delta(tool_calls=[{"index": 0, "id": identifier, "type": "function",
                                       "function": {"name": "web_search", "arguments": RAW_ARGS[:17]}}])
                self.delta(tool_calls=[{"index": 0, "function": {"arguments": RAW_ARGS[17:]}}])
                self.event({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
            else:
                for part in ("<thi", "nk>final p", "lanning</th", "ink>Final ", "**answer**."):
                    self.delta(content=part)
                    if part == "ink>Final " and (gate := omlx.content_gate) is not None:
                        gate.wait(timeout=3)
                assistant = {"role": "assistant", "content": "<think>final planning</think>Final **answer**."}
                omlx.pending_prefixes.add(key_for([*messages, assistant], tools))
                self.event({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            self.event({"choices": [], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def event(self, event):
        self.wfile.write(b"data: " + encode(event) + b"\r\n\r\n")
        self.wfile.flush()

    def delta(self, **delta):
        self.event({"choices": [{"index": 0, "delta": delta}]})


class OfflineCase(unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.stack = self.enterContext(ExitStack())
        self.stack.enter_context(patch.dict("os.environ", {"no_proxy": "*"}, clear=True))
        resolve, connect = socket.getaddrinfo, socket.socket.connect

        def local_resolve(host, port, *args, **kwargs):
            if host not in ("127.0.0.1", "::1") or str(port) == "18100":
                raise AssertionError(f"Unmocked network resolution: {host}:{port}")
            return resolve(host, port, *args, **kwargs)

        def local_connect(sock, address):
            if address[0] not in ("127.0.0.1", "::1") or address[1] == 18100:
                raise AssertionError(f"Unmocked network connection: {address}")
            return connect(sock, address)

        self.stack.enter_context(patch("socket.getaddrinfo", side_effect=local_resolve))
        self.stack.enter_context(patch.object(socket.socket, "connect", local_connect))

    def db_path(self):
        return Path(self.stack.enter_context(tempfile.TemporaryDirectory(dir=Path(__file__).parent))) / "chat.sqlite3"

    def mock_omlx(self):
        mock = MockOMLX()
        url = self.stack.enter_context(serve(mock))
        return mock, OMLXClient(url, timeout=1.5, control_timeout=1, poll_interval=0.005)


class WebChatHTTPTests(OfflineCase):
    def setUp(self):
        super().setUp()
        self.mock, self.client = self.mock_omlx()
        self.server = WebChatServer(("127.0.0.1", 0), client=self.client, db_path=self.db_path())
        self.server.RequestHandlerClass.log_message = lambda *args: None
        self.url = self.stack.enter_context(serve(self.server))
        self.search = self.stack.enter_context(patch("orchestrator.run_web_search", side_effect=results))

    def request(self, path, *, method="GET", body=None):
        data = encode(body) if body is not None else None
        request = Request(self.url + path, data=data, method=method, headers={"Content-Type": "application/json"})
        return urlopen(request, timeout=3)

    def api(self, path, **kwargs):
        with self.request(path, **kwargs) as response:
            return response.status, json.load(response)

    def new_chat(self):
        status, chat = self.api("/api/chats", method="POST", body={})
        self.assertEqual(status, 201)
        return chat["id"]

    def stream(self, chat_id, message="Who visited Dublin?", **options):
        with self.request("/api/chat/stream", method="POST", body={"chat_id": chat_id, "message": message, **options}) as response:
            self.assertEqual(response.headers.get_content_type(), "text/event-stream")
            self.assertEqual(response.headers["Cache-Control"], "no-cache")
            self.assertEqual(response.headers["X-Accel-Buffering"], "no")
            events = []
            for line in response:
                if line.startswith(b"event: "):
                    kind = line[7:].decode().strip()
                elif line.startswith(b"data: "):
                    events.append((kind, json.loads(line[6:])))
            return events

    def start_job(self, message="Hello", **options):
        status, job = self.api("/api/chat/start", method="POST", body={"message": message, **options})
        self.assertEqual(status, 202)
        self.assertIn(job["status"], ("queued", "running"))
        return job

    @contextmanager
    def raw_stream(self, path, body=None):
        host, port = self.server.server_address
        with socket.create_connection((host, port), timeout=3) as sock:
            method = "POST" if body is not None else "GET"
            request = f"{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\n"
            data = b""
            if body is not None:
                data = encode(body)
                request += f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n"
            sock.sendall((request + "\r\n").encode() + data)
            with sock.makefile("rb") as wire:
                self.assertEqual(wire.readline().strip(), b"HTTP/1.1 200 OK")
                headers = {}
                while (line := wire.readline()) != b"\r\n":
                    self.assertTrue(line, "HTTP headers ended prematurely")
                    name, value = line.split(b":", 1)
                    headers[name.lower()] = value.strip()
                self.assertEqual(headers[b"transfer-encoding"], b"chunked")
                self.assertEqual(headers[b"content-type"], b"text/event-stream; charset=utf-8")
                self.assertEqual(headers[b"cache-control"], b"no-cache")
                self.assertEqual(headers[b"x-accel-buffering"], b"no")
                self.assertEqual(headers[b"connection"], b"close")
                self.assertNotIn(b"content-length", headers)
                yield wire

    def chunks(self, wire):
        while True:
            line = wire.readline()
            self.assertRegex(line, rb"^[0-9a-f]+\r\n\Z")
            size = int(line, 16)
            if size == 0:
                self.assertEqual(line + wire.read(2), b"0\r\n\r\n")
                self.assertEqual(wire.read(), b"")
                return
            data = wire.read(size)
            self.assertEqual(len(data), size)
            self.assertEqual(wire.read(2), b"\r\n")
            yield data

    def job_event(self, chunk):
        seq, name, data, blank = chunk.decode().splitlines()
        self.assertTrue(seq.startswith("id: "))
        self.assertTrue(name.startswith("event: "))
        self.assertTrue(data.startswith("data: "))
        self.assertEqual(blank, "")
        return int(seq[4:]), name[7:], json.loads(data[6:])

    def job_events(self, job_id, after=0):
        with self.raw_stream(f"/api/chat/jobs/{job_id}/events?after={after}") as wire:
            return [self.job_event(chunk) for chunk in self.chunks(wire) if not chunk.startswith(b":")]

    def assert_prefill_heartbeats(self, chunks):
        token = next(i for i, chunk in enumerate(chunks) if b"event: reasoning\n" in chunk)
        self.assertGreaterEqual(chunks[:token].count(b": keepalive\n\n"), 2)
        self.assertIn(b"event: done\n", chunks[-1])

    def test_full_search_swap_and_exact_ssd_prefix(self):
        chat_id = self.new_chat()
        events = self.stream(chat_id, web_search=True)
        self.assertEqual([data["phase"] for kind, data in events if kind == "phase"], [
            "prefilling", "searching", "unloading_main", "loading_summarizer", "compressing",
            "unloading_summarizer", "reloading_main", "answering", "prefilling",
        ])
        self.assertEqual(self.mock.calls, [
            ("status", MAIN), ("stream", MAIN), ("unload", MAIN),
            ("status", MAIN), ("status", None), ("load", SUMMARY), ("compress", SUMMARY),
            ("unload", SUMMARY), ("load", MAIN), ("stream", MAIN),
        ])
        self.search.assert_called_once_with("Dublin α", max_results=2)
        first, compression, second = self.mock.requests
        self.assertEqual(encode(first["tools"]), encode(second["tools"]))
        self.assertEqual(first["tools"], [WEB_SEARCH_TOOL])
        self.assertEqual(first["stream_options"], {"include_usage": True})
        expected_prefix = [*first["messages"], expected_call(1)]
        self.assertEqual(encode(second["messages"][:-1]), encode(expected_prefix))
        self.assertIn(key_for(expected_prefix, first["tools"]), self.mock.ssd_prefixes)
        self.assertEqual(second["messages"][-1], {"role": "tool", "tool_call_id": "call_1", "name": "web_search", "content": BRIEF})
        self.assertEqual(compression["temperature"], 0.0)
        self.assertEqual(compression["max_tokens"], 2048)
        self.assertEqual(compression["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(compression["model"], SUMMARY)
        self.assertEqual(events[-1][0], "done")
        telemetry = events[-1][1]["telemetry"]
        self.assertGreater(telemetry["cached_tokens"], 0)
        self.assertGreater(telemetry["swap_total_s"], 0)
        self.assertEqual(telemetry["cache_hit_pct"], telemetry["cached_tokens"] / 125 * 100)
        self.assertEqual(telemetry["prompt_eval_duration"], 0.0007)
        brief = next(data for kind, data in events if kind == "compressed_brief")
        self.assertEqual(brief["brief"], BRIEF)
        self.assertEqual(brief["compressed_chars"], len(BRIEF))
        self.assertEqual(brief["raw_chars"], telemetry["raw_search_chars"])
        self.assertGreater(brief["ratio"], 1)
        self.assertFalse(brief["used_fallback"])
        self.assertIn("Final **answer**.", "".join(data["text"] for kind, data in events if kind == "content"))
        self.assertNotIn("<think>", "".join(data["text"] for kind, data in events if kind == "content"))
        self.assertIn("native alternate private tool planning", "".join(data["text"] for kind, data in events if kind == "reasoning"))
        _, saved = self.api("/api/chats/" + chat_id)
        self.assertEqual(saved["messages"][2], expected_call(1))
        self.assertEqual(saved["turns"][0]["telemetry"], telemetry)
        self.assertEqual(saved["turns"][0]["compressed_briefs"][0]["brief"], BRIEF)

    def test_multiround_limit_keeps_tools_and_requires_final_pass(self):
        self.mock.searches_per_turn = 5
        events = self.stream(self.new_chat(), web_search=True, max_search_rounds=2)
        self.assertEqual(self.search.call_count, 2)
        self.assertEqual(events[-1][0], "done")
        telemetry = events[-1][1]["telemetry"]
        self.assertEqual(telemetry["search_rounds"], 2)
        self.assertEqual(len(telemetry["rounds_telemetry"]), 3)
        passes = [p for p in self.mock.requests if p["stream"]]
        self.assertEqual(len(passes), 3)
        for previous, following in zip(passes, passes[1:]):
            self.assertEqual(encode(previous["messages"]), encode(following["messages"][:-2]))
            self.assertEqual(encode(previous["tools"]), encode(following["tools"]))
        for p in passes:
            self.assertNotIn("tool_choice", p)
        self.assertIn("[Search budget reached", passes[-1]["messages"][-1]["content"])
        self.assertGreater(telemetry["cached_tokens"], 0)
        self.assertGreater(telemetry["max_cached_tokens"], 0)

    def test_no_search_loads_main_without_swapping(self):
        self.mock.loaded = None
        events = self.stream(self.new_chat(), web_search=False)
        self.assertEqual(self.mock.calls, [("status", None), ("load", MAIN), ("stream", MAIN)])
        self.assertNotIn("tools", self.mock.requests[0])
        self.search.assert_not_called()
        self.assertEqual(events[-1][1]["telemetry"]["swap_total_s"], 0.0)
        self.assertEqual([data["phase"] for kind, data in events if kind == "phase"], ["loading_main", "prefilling"])

    def test_zero_search_rounds_still_answers(self):
        events = self.stream(self.new_chat(), web_search=True, max_search_rounds=0)
        self.assertEqual(events[-1][0], "done")
        self.search.assert_not_called()
        for req in self.mock.requests:
            self.assertNotIn("tool_choice", req)
            self.assertEqual(req["tools"], [WEB_SEARCH_TOOL])
        self.assertGreater(events[-1][1]["telemetry"]["cached_tokens"], 0)

    def test_summarizer_receives_user_question_disable_thinking_and_rich_brief(self):
        rich_brief = "\n".join(
            f"- Finding {i}: Exact benchmark metric {i * 17.5:.1f} tok/s on 2026-12-07 with full citation https://example.com/report/{i}"
            for i in range(1, 25)
        )
        self.assertGreater(len(rich_brief), 1500)
        with patch("test_webchat.BRIEF", rich_brief):
            events = self.stream(
                self.new_chat(),
                message="Compare Rust 1.85 and DeepSeek V4.1 benchmarks",
                web_search=True,
                max_search_rounds=2,
            )
        self.assertEqual(events[-1][0], "done")
        sum_req = next(req for req in self.mock.requests if req["model"] == SUMMARY)
        self.assertEqual(sum_req["max_tokens"], 2048)
        self.assertEqual(sum_req["chat_template_kwargs"], {"enable_thinking": False})
        self.assertIn("Compare Rust 1.85 and DeepSeek V4.1 benchmarks", sum_req["messages"][1]["content"])
        self.assertIn("Search query:", sum_req["messages"][1]["content"])
        brief_ev = next(data for kind, data in events if kind == "compressed_brief")
        self.assertFalse(brief_ev["used_fallback"])
        self.assertGreater(brief_ev["compressed_chars"], 1500)
        self.assertEqual(brief_ev["brief"], rich_brief)

    def test_fallback_after_compression_error(self):
        self.mock.fail_compression = True
        events = self.stream(self.new_chat(), web_search=True)
        expected = extractive_fallback_brief("Dublin α", results("Dublin α", 2))
        brief = next(data for kind, data in events if kind == "compressed_brief")
        self.assertTrue(brief["used_fallback"])
        self.assertEqual(brief["brief"], expected)
        self.assertEqual(self.mock.requests[-1]["messages"][-1]["content"], expected)
        self.assertEqual(self.mock.calls[-3:], [("unload", SUMMARY), ("load", MAIN), ("stream", MAIN)])
        self.assertEqual(self.mock.loaded, MAIN)
        self.assertGreater(events[-1][1]["telemetry"]["cached_tokens"], 0)

    def test_fallback_after_summary_load_error(self):
        self.mock.fail_summary_load = True
        events = self.stream(self.new_chat(), web_search=True)
        self.assertTrue(next(data for kind, data in events if kind == "compressed_brief")["used_fallback"])
        self.assertNotIn(("compress", SUMMARY), self.mock.calls)
        self.assertEqual(self.mock.loaded, MAIN)
        self.assertEqual(events[-1][0], "done")

    def test_same_model_compresses_without_swap(self):
        events = self.stream(self.new_chat(), web_search=True, summarizer_model=MAIN)
        self.assertEqual(self.mock.calls, [("status", MAIN), ("stream", MAIN), ("compress", MAIN), ("stream", MAIN)])
        self.assertEqual(events[-1][1]["telemetry"]["swap_total_s"], 0.0)

    def test_disabled_summarizer_uses_extractive_brief(self):
        events = self.stream(self.new_chat(), web_search=True, summarizer_model="")
        self.assertEqual(self.mock.calls, [("status", MAIN), ("stream", MAIN), ("stream", MAIN)])
        self.assertTrue(next(data for kind, data in events if kind == "compressed_brief")["used_fallback"])

    def test_followup_restores_persisted_prefix_and_crud(self):
        chat_id = self.new_chat()
        route = "/api/chats/" + chat_id
        self.stream(chat_id, web_search=True)
        _, first = self.api(route)
        self.assertEqual(first["title"], "Who visited Dublin?")
        self.assertEqual(first["messages"][0], {"role": "system", "content": SYSTEM_PROMPT})
        self.mock.searches_per_turn = 0
        self.stream(chat_id, "And the previous year?", web_search=True)
        followup = self.mock.requests[-1]
        self.assertEqual(encode(followup["messages"][:-1]), encode(first["messages"]))
        self.assertEqual(encode(followup["tools"]), encode(self.mock.requests[0]["tools"]))
        self.assertEqual(followup["messages"][-1], {"role": "user", "content": "And the previous year?"})
        _, saved = self.api(route)
        self.assertEqual(len(saved["turns"]), 2)
        self.assertEqual(saved["turns"][1]["user_content"], "And the previous year?")
        _, index = self.api("/api/chats")
        self.assertEqual(index["chats"][0]["id"], chat_id)
        self.assertEqual(self.api(route, method="DELETE"), (200, {"status": "ok"}))
        self.assertEqual(self.api("/api/chats"), (200, {"chats": []}))
        with self.assertRaises(HTTPError) as error:
            self.api(route)
        with error.exception:
            self.assertEqual(error.exception.code, 404)

    def test_sse_prefill_is_flushed_before_upstream_answer(self):
        self.mock.gate = threading.Event()
        try:
            with self.request("/api/chat/stream", method="POST", body={"chat_id": self.new_chat(), "message": "Hello"}) as response:
                self.assertEqual(response.readline(), b"event: phase\n")
                self.assertEqual(json.loads(response.readline()[6:]), {"phase": "prefilling"})
                self.mock.gate.set()
                body = response.read()
                self.assertIn(b"event: done\n", body)
        finally:
            self.mock.gate.set()

    def test_disconnect_leaves_incomplete_turn_unsaved(self):
        self.mock.gate = threading.Event()
        chat_id = self.new_chat()
        try:
            with self.request("/api/chat/stream", method="POST", body={"chat_id": chat_id, "message": "Stop this"}) as response:
                self.assertEqual(response.readline(), b"event: phase\n")
        finally:
            self.mock.gate.set()
        self.assertTrue(self.server.inference_lock.acquire(timeout=3))
        self.server.inference_lock.release()
        _, chat = self.api("/api/chats/" + chat_id)
        self.assertEqual(chat["messages"], [])
        self.assertEqual(chat["turns"], [])

    def test_job_events_use_chunked_framing_and_prefill_heartbeats(self):
        self.server.keepalive_interval = 0.05
        self.mock.prefill_delay = 0.2
        job = self.start_job("A café in Dublin", temperature=0.25, max_tokens=125)
        with self.raw_stream(f"/api/chat/jobs/{job['job_id']}/events") as wire:
            chunks = list(self.chunks(wire))
        self.assert_prefill_heartbeats(chunks)
        events = [self.job_event(chunk) for chunk in chunks if not chunk.startswith(b":")]
        self.assertEqual([seq for seq, _, _ in events], list(range(1, len(events) + 1)))
        self.assertEqual(events[0][1], "start")
        self.assertEqual(events[0][2]["message"], "A café in Dublin")
        self.assertEqual(events[-1][1], "done")
        self.assertEqual(self.mock.requests[-1]["temperature"], 0.25)
        self.assertEqual(self.mock.requests[-1]["max_tokens"], 125)

    def test_legacy_stream_uses_chunked_framing_and_prefill_heartbeats(self):
        self.server.keepalive_interval = 0.05
        self.mock.prefill_delay = 0.2
        with self.raw_stream("/api/chat/stream", {"chat_id": self.new_chat(), "message": "Hello"}) as wire:
            chunks = list(self.chunks(wire))
        self.assert_prefill_heartbeats(chunks)
        self.assertTrue(chunks[0].startswith(b"event: phase\n"))

    def test_job_survives_disconnect_and_replays_every_remaining_event(self):
        gate = self.mock.prefill_gate = threading.Event()
        job = self.start_job()
        job_id = job["job_id"]
        try:
            with self.raw_stream(f"/api/chat/jobs/{job_id}/events?after=0") as wire:
                first = self.job_event(next(self.chunks(wire)))
                self.assertEqual(first[:2], (1, "start"))
            self.assertTrue(self.mock.prefill_started.wait(timeout=1))
        finally:
            gate.set()
        self.assertTrue(self.server.inference_lock.acquire(timeout=3))
        self.server.inference_lock.release()
        chat = self.server.storage.get_chat(job["chat_id"])
        self.assertEqual(chat["turns"][0]["assistant_content"], "Final **answer**.")
        self.assertEqual(chat["messages"][-1]["content"], "<think>final planning</think>Final **answer**.")

        remaining = self.job_events(job_id, after=first[0])
        self.assertEqual([seq for seq, _, _ in remaining], list(range(2, len(remaining) + 2)))
        self.assertEqual(remaining[-1][1], "done")
        self.assertEqual([first, *remaining], self.job_events(job_id))
        self.assertEqual(self.job_events(job_id, after=remaining[-1][0]), [])

    def test_active_job_is_visible_in_chat_and_index_until_finished(self):
        gate = self.mock.prefill_gate = threading.Event()
        job = self.start_job()
        job_id = job["job_id"]
        chat_path = "/api/chats/" + job["chat_id"]
        try:
            self.assertTrue(self.mock.prefill_started.wait(timeout=1))
            self.assertEqual(self.api(chat_path)[1]["active_job_id"], job_id)
            self.assertEqual(self.api("/api/chats")[1]["chats"][0]["active_job_id"], job_id)
            active = self.api(chat_path + "/active_job")[1]
            self.assertEqual(active, {"active_job_id": job_id, "status": "running", "last_seq": 2})
        finally:
            gate.set()
        self.assertEqual(self.job_events(job_id)[-1][1], "done")
        chat = self.api(chat_path)[1]
        self.assertIsNone(chat["active_job_id"])
        self.assertEqual(chat["turns"][0]["assistant_content"], "Final **answer**.")
        self.assertIsNone(self.api("/api/chats")[1]["chats"][0]["active_job_id"])
        self.assertEqual(self.api(chat_path + "/active_job")[1], {
            "active_job_id": None, "status": None, "last_seq": 0,
        })

    def test_cancel_streaming_job_leaves_server_ready_for_next_job(self):
        gate = self.mock.content_gate = threading.Event()
        job = self.start_job()
        job_path = "/api/chat/jobs/" + job["job_id"]
        try:
            with self.raw_stream(job_path + "/events") as wire:
                chunks = self.chunks(wire)
                for chunk in chunks:
                    seq, kind, data = self.job_event(chunk)
                    if kind == "content":
                        break
                self.assertEqual(data, {"text": "Final "})
                started = time.monotonic()
                self.assertEqual(self.api(job_path + "/cancel", method="POST"), (
                    200, {"job_id": job["job_id"], "status": "cancelling"},
                ))
                self.assertEqual([self.job_event(chunk) for chunk in chunks], [(seq + 1, "cancelled", {})])
                self.assertLess(time.monotonic() - started, 1)
            self.assertEqual(self.server.storage.get_chat(job["chat_id"])["turns"], [])
            self.mock.content_gate = None
            next_job = self.start_job("Next", chat_id=job["chat_id"])
            self.assertEqual(self.job_events(next_job["job_id"])[-1][1], "done")
            self.assertEqual(self.server.storage.get_chat(job["chat_id"])["turns"][0]["user_content"], "Next")
        finally:
            gate.set()

    def test_cancel_prefill_closes_upstream_socket_before_response_headers(self):
        gate = self.mock.prefill_gate = threading.Event()
        job = self.start_job()
        try:
            self.assertTrue(self.mock.prefill_started.wait(timeout=1))
            self.api(f"/api/chat/jobs/{job['job_id']}/cancel", method="POST")
            peer = self.mock.prefill_socket
            self.assertTrue(select.select([peer], [], [], 1)[0], "oMLX connection is still open")
            self.assertEqual(peer.recv(1, socket.MSG_PEEK), b"")
            self.assertEqual(self.job_events(job["job_id"])[-1][1], "cancelled")
        finally:
            gate.set()

    def test_cancel_during_compression_restores_main_model(self):
        gate = self.mock.compression_gate = threading.Event()
        job = self.start_job(web_search=True)
        try:
            self.assertTrue(self.mock.compression_started.wait(timeout=1))
            self.assertEqual(self.mock.loaded, SUMMARY)
            self.api(f"/api/chat/jobs/{job['job_id']}/cancel", method="POST")
            self.assertEqual(self.job_events(job["job_id"])[-1][1], "cancelled")
            self.assertEqual(self.mock.calls[-2:], [("unload", SUMMARY), ("load", MAIN)])
            self.assertEqual(self.mock.loaded, MAIN)
            self.assertEqual(self.server.storage.get_chat(job["chat_id"])["turns"], [])
        finally:
            gate.set()

    def test_queued_cancel_finishes_without_entering_inference(self):
        gate = self.mock.prefill_gate = threading.Event()
        first = self.start_job()
        try:
            self.assertTrue(self.mock.prefill_started.wait(timeout=1))
            second = self.start_job("Never run")
            job_id = second["job_id"]
            active_path = f"/api/chats/{second['chat_id']}/active_job"
            self.assertEqual(self.api(active_path)[1], {"active_job_id": job_id, "status": "queued", "last_seq": 2})
            self.assertEqual(self.api(f"/api/chat/jobs/{job_id}/cancel", method="POST"), (
                200, {"job_id": job_id, "status": "cancelled"},
            ))
            self.assertEqual([kind for _, kind, _ in self.job_events(job_id)], ["start", "phase", "cancelled"])
            self.assertIsNone(self.api(active_path)[1]["active_job_id"])
            self.assertEqual(len(self.mock.requests), 1)
        finally:
            gate.set()
        self.assertEqual(self.job_events(first["job_id"])[-1][1], "done")

    def test_routes_and_graceful_model_error(self):
        with self.request("/") as response:
            self.assertIn(b"DeepSeek WebChat", response.read())
            self.assertIn("connect-src 'self'", response.headers["Content-Security-Policy"])
        self.assertEqual(self.api("/api/health")[1]["status"], "ok")
        self.assertEqual(self.api("/api/config")[1]["main_model"], MAIN)
        self.assertEqual(self.api("/api/models")[1]["models"][0], {"id": MAIN, "loaded": True})
        self.mock.fail_status = True
        with self.assertRaises(HTTPError) as error:
            self.api("/api/models")
        with error.exception:
            self.assertEqual(error.exception.code, 503)
            self.assertEqual(json.load(error.exception)["status"], "offline")


class OMLXTests(OfflineCase):
    def test_load_409_polls_or_retries_and_encodes_id(self):
        mock, client = self.mock_omlx()
        model = "team/model name + α"
        mock.loaded = None
        mock.inflight_load[model] = 1
        mock.load_attempts[model] = 1
        client.load_model(model)
        self.assertEqual(mock.calls, [("load", model), ("status", model)])
        client.unload_model(model)
        client.unload_model(model)  # HTTP 400 is already unloaded.
        mock.load_attempts[model] = 1
        client.load_model(model)
        self.assertEqual(mock.calls[-3:], [("load", model), ("status", None), ("load", model)])

    def test_api_key_and_native_and_fragmented_reasoning(self):
        mock, client = self.mock_omlx()
        mock.require_key = "private-test-key"
        with self.assertRaises(OMLXError) as error:
            client.list_models_status()
        self.assertEqual(error.exception.status, 401)
        with patch.dict("os.environ", {"OMLX_API_KEY": mock.require_key}):
            client = OMLXClient(client.base_url)
        events = list(client.stream_chat_completion(MAIN, [{"role": "user", "content": "Hello"}]))
        self.assertEqual("".join(e["text"] for e in events if e["event"] == "reasoning"), "native alternate final planning")
        self.assertEqual("".join(e["text"] for e in events if e["event"] == "content"), "Final **answer**.")
        self.assertEqual(events[-1]["message"]["content"], "<think>final planning</think>Final **answer**.")

    def test_closing_generator_during_swap_restores_main(self):
        mock, client = self.mock_omlx()
        self.stack.enter_context(patch("orchestrator.run_web_search", side_effect=results))
        stream = run_turn(client, [{"role": "user", "content": "Research"}], web_search=True)
        try:
            for event in stream:
                if event.get("phase") == "compressing":
                    self.assertEqual(mock.loaded, SUMMARY)
                    break
            else:
                self.fail("Never entered the compression stage.")
        finally:
            stream.close()
        self.assertEqual(mock.calls[-2:], [("unload", SUMMARY), ("load", MAIN)])
        self.assertEqual(mock.loaded, MAIN)

    def test_interleaved_tool_fragments_preserve_raw_arguments_and_usage(self):
        first_argument = '{ "query": "first" }'
        second_argument = '{\n "query": "second"\n}'
        def fragment(index, function, **fields):
            return {"choices": [{"index": 0, "delta": {
                "tool_calls": [{"index": index, "function": function, **fields}],
            }}]}

        chunks = [
            fragment(1, {"name": "web_search", "arguments": second_argument[:4]}, id="call_second"),
            fragment(0, {"name": "web_", "arguments": first_argument[:9]}, id="call_"),
            fragment(1, {"arguments": second_argument[4:]}),
            fragment(0, {"name": "search", "arguments": first_argument[9:]}, id="first"),
            {"choices": [], "cached_tokens": 9, "usage": {"prompt_tokens": 17}},
        ]
        data = b"".join(b"data: " + encode(chunk) + b"\n\n" for chunk in chunks) + b"data: [DONE]\n\n"
        with patch("omlx_client.urlopen", return_value=io.BytesIO(data)):
            events = list(OMLXClient(api_key="").stream_chat_completion(MAIN, []))
        self.assertEqual(events[0]["tool_calls"], [
            {"id": "call_first", "type": "function", "function": {"name": "web_search", "arguments": first_argument}},
            {"id": "call_second", "type": "function", "function": {"name": "web_search", "arguments": second_argument}},
        ])
        self.assertEqual(events[1], {"event": "usage", "usage": {"prompt_tokens": 17, "cached_tokens": 9}})
        self.assertIsNone(events[-1]["message"]["content"])

    def test_think_splitter_handles_every_tag_boundary(self):
        source = "a<think>first</think>b<think>second</think>c<th"
        splitter = ThinkSplitter()
        events = [event for char in source for event in splitter.feed(char)] + list(splitter.finish())
        self.assertEqual("".join(s for channel, s in events if channel == "content"), "abc<th")
        self.assertEqual("".join(s for channel, s in events if channel == "reasoning"), "firstsecond")
        self.assertEqual(visible_content("before<think>unfinished"), "before")


class SearchTests(OfflineCase):
    def test_duckduckgo_html_and_lite_fixtures(self):
        self.assertEqual(parse_duckduckgo_html(HTML), [
            SearchResult("Dublin & alpha", "https://example.com/report?x=%20", "Recorded 23 visits."),
        ])
        self.assertEqual(parse_duckduckgo_html(LITE), [
            SearchResult("Lite title", "https://example.org/lite", "Lite snippet"),
        ])

    def test_tavily_payload_fixture_and_request_contract(self):
        self.assertEqual(parse_tavily_results(TAVILY), [
            SearchResult("A report", "https://example.com/report", "Date: 10 May 2025."),
        ])
        with patch.dict("os.environ", {"TAVILY_API_KEY": "mock-key"}), patch(
            "web_search.urlopen", return_value=io.BytesIO(encode(TAVILY)),
        ) as send:
            answer = run_web_search("test query", max_results=3, fetch_pages=False)
        self.assertEqual(answer.provider, "tavily")
        request = send.call_args.args[0]
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.full_url, TAVILY_URL)
        self.assertEqual(request.get_header("Authorization"), "Bearer mock-key")
        self.assertEqual(json.loads(request.data), {
            "query": "test query", "max_results": 3, "include_raw_content": False, "search_depth": "basic",
        })

    def test_provider_override_and_lite_fallback(self):
        with patch.dict("os.environ", {"TAVILY_API_KEY": "mock-key", "WEBCHAT_SEARCH_PROVIDER": "ddg"}), patch(
            "web_search.urlopen", side_effect=[io.BytesIO(b""), io.BytesIO(LITE.encode())],
        ) as send:
            answer = run_web_search("spaces & ampersand", fetch_pages=False)
        self.assertEqual(answer.provider, "duckduckgo")
        self.assertEqual(answer[0].title, "Lite title")
        self.assertEqual([call.args[0].full_url for call in send.call_args_list], [
            DDG_HTML + "?q=spaces+%26+ampersand", DDG_LITE + "?q=spaces+%26+ampersand",
        ])

    def test_tavily_error_falls_back_to_duckduckgo(self):
        with patch.dict("os.environ", {"TAVILY_API_KEY": "mock-key"}), patch(
            "web_search.urlopen", side_effect=[URLError("mock timeout"), io.BytesIO(HTML.encode())],
        ):
            answer = run_web_search("fallback", fetch_pages=False)
        self.assertEqual(answer.provider, "duckduckgo")
        self.assertEqual(len(answer), 1)

    def test_page_extraction_is_concurrent_and_capped(self):
        self.assertEqual(extract_page_text(
            "<head><title>Hidden</title></head><nav>Nav</nav><div>Visible &amp; <b>bold</b>"
            "<script>Hidden</script><style>Hidden</style><p>Paragraph</p></div><footer>Footer</footer>",
        ), "Visible & bold Paragraph")
        batch = [SearchResult(str(index), f"https://example.com/{index}") for index in range(5)]
        barrier = threading.Barrier(len(batch), timeout=1)
        def page(_url):
            barrier.wait()
            return "a" * 6000

        with patch("web_search._fetch_page", side_effect=page), patch("web_search._ddg_search", return_value=batch):
            answer = run_web_search("concurrent")
        self.assertEqual([len(result.content) for result in answer], [5000, 5000, 5000, 5000, 4000])
        self.assertEqual(len(format_search_context(answer)), 24000)

    def test_page_fetch_follows_redirects_and_extracts_content(self):
        class Page(io.BytesIO):
            def __init__(self, status, headers, body=b""):
                super().__init__(body)
                self.status = status
                self.headers = Message()
                for key, value in headers.items():
                    self.headers[key] = value

            def getheader(self, name):
                return self.headers.get(name)

        redirect = MagicMock()
        redirect.getresponse.return_value = Page(302, {"Location": "/report?year=2025"})
        page = MagicMock()
        page.getresponse.return_value = Page(200, {"Content-Type": "text/html; charset=iso-8859-1"},
                                             "<nav>omit</nav><main>Café</main>".encode("latin-1"))
        with patch("web_search._public_connection", side_effect=[redirect, page]):
            self.assertEqual(_fetch_page("https://example.com/start"), "Café")
        self.assertEqual(redirect.request.call_args.args, ("GET", "/start"))
        self.assertEqual(page.request.call_args.args, ("GET", "/report?year=2025"))
        redirect.close.assert_called_once_with()
        page.close.assert_called_once_with()

    def test_page_fetch_rejects_loopback_before_connecting(self):
        with self.assertRaisesRegex(ValueError, "public addresses"):
            _fetch_page("http://127.0.0.1/")

    def test_extractive_brief_preserves_urls_and_budget(self):
        examples = results("example")
        brief = extractive_fallback_brief("example", examples, 110)
        self.assertLessEqual(len(brief), 110)
        for result in examples:
            self.assertIn(result.url, brief)
        self.assertEqual(brief, extractive_fallback_brief("example", examples, 110))


class StorageTests(OfflineCase):
    def test_crud_persistence_and_stale_write_rollback(self):
        path = self.db_path()
        store = ChatStorage(path)
        chat = store.create_chat()
        chat_id = chat["id"]
        transcript = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": " Question "},
                      {"role": "assistant", "content": "Answer"}]
        turn = {"user_content": " Question ", "assistant_content": "Answer", "reasoning": "Reason",
                "search_results": [], "compressed_briefs": [], "telemetry": {"cached_tokens": 17},
                "settings": {"web_search": False}}
        store.save_turn(chat_id, [], transcript, turn)
        with self.assertRaises(TranscriptConflict):
            store.save_turn(chat_id, [], transcript, turn)
        reopened = ChatStorage(path)
        self.assertEqual(reopened.get_messages(chat_id), transcript)
        self.assertEqual(len(reopened.get_chat(chat_id)["turns"]), 1)
        self.assertEqual(reopened.list_chats()[0]["title"], "Question")
        self.assertEqual(reopened.get_chat(chat_id)["turns"][0]["reasoning"], "Reason")
        reopened.delete_chat(chat_id)
        self.assertEqual(store.list_chats(), [])
        with self.assertRaises(ChatNotFound):
            store.get_chat(chat_id)


if __name__ == "__main__":
    unittest.main()
