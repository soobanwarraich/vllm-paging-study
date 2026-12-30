#!/usr/bin/env python3
"""Fake /v1/completions server (sleeps ~per token) to test the client without a GPU."""
import argparse
import asyncio

from aiohttp import web


async def completions(req):
    d = await req.json()
    n = int(d["max_tokens"])
    await asyncio.sleep(n * req.app["per_token"])
    return web.json_response({"usage": {"completion_tokens": n if d.get("ignore_eos") else max(1, n - 1)}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--per-token", type=float, default=0.001)
    a = ap.parse_args()
    app = web.Application()
    app["per_token"] = a.per_token
    app.add_routes([web.post("/v1/completions", completions)])
    web.run_app(app, port=a.port, print=None)
