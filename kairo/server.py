"""Serve the page and answer its camera frames. Only this computer can connect."""
from __future__ import annotations

import asyncio
import json
import mimetypes
from http import HTTPStatus
from pathlib import Path

import cv2
import numpy as np
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response

from .pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
PAGES = {"/": "index.html", "/index.html": "index.html"}


def page(connection, request):
    if request.path == "/see":
        return None  # carry on and open the socket
    name = PAGES.get(request.path.split("?")[0])
    if not name:
        return connection.respond(HTTPStatus.NOT_FOUND, "Not found\n")
    body = (ROOT / name).read_bytes()
    kind = mimetypes.guess_type(name)[0] or "application/octet-stream"
    headers = Headers({"Content-Type": f"{kind}; charset=utf-8", "Content-Length": str(len(body)), "Cache-Control": "no-store"})
    return Response(200, "OK", headers, body)


def command(eyes: Pipeline, ask: dict) -> dict:
    do = ask.get("do")
    if do == "layers":
        eyes.layers = {v for v in ask.get("on", []) if v in ("shape", "motion")}
    elif do == "teach":
        return {"teaching": {"name": eyes.teach(str(ask.get("name", ""))), "done": 0}}
    elif do == "forget":
        eyes.memory.forget(str(ask.get("name", "")))
    elif do == "test":
        return {"test": eyes.memory.test() or "Record at least two takes of two gestures first."}
    return {"learned": {n: len(t) for n, t in eyes.memory.takes.items()}}


def picture(message: bytes) -> np.ndarray | None:
    """Raw pixels ("KRAW", width, height, RGBA) or any compressed picture."""
    if message[:4] == b"KRAW" and len(message) > 8:
        w, h = int.from_bytes(message[4:6], "big"), int.from_bytes(message[6:8], "big")
        if w * h * 4 != len(message) - 8 or not w * h or max(w, h) > 1920:
            return None
        return cv2.cvtColor(np.frombuffer(message, np.uint8, offset=8).reshape(h, w, 4), cv2.COLOR_RGBA2BGR)
    return cv2.imdecode(np.frombuffer(message, np.uint8), cv2.IMREAD_COLOR) if message else None


async def talk(socket, eyes: Pipeline):
    await socket.send(json.dumps({"hello": "kairo", "opencv": cv2.__version__, **command(eyes, {})}))
    eyes.tracker.reset()
    eyes.followed.clear()
    try:
        async for message in socket:
            if isinstance(message, str):
                try:
                    reply = command(eyes, json.loads(message))
                except (ValueError, AttributeError):
                    reply = {"error": "That message was not understood."}
            else:
                frame = picture(message)
                if frame is None or max(frame.shape) > 1920:
                    reply = {"error": "That picture could not be read."}
                else:
                    reply = {"frame": True, **await asyncio.to_thread(eyes, frame)}
            await socket.send(json.dumps(reply))
    except ConnectionClosed:
        pass


async def run(port: int = 7124, ready=None) -> None:
    eyes = Pipeline()
    busy = asyncio.Lock()

    async def one_at_a_time(socket):
        if busy.locked():
            await socket.close(1013, "Kairo is already open in another tab")
            return
        async with busy:
            await talk(socket, eyes)

    allowed = [f"http://127.0.0.1:{port}", f"http://localhost:{port}"]
    async with serve(one_at_a_time, "127.0.0.1", port, origins=allowed, process_request=page, max_size=9_000_000, compression=None):
        if ready:
            ready(f"http://127.0.0.1:{port}")
        await asyncio.get_running_loop().create_future()
