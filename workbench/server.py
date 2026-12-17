"""Run HTML component callbacks outside the ASGI event loop."""

from __future__ import annotations

import asyncio
from functools import wraps
from typing import Callable


def threaded_server_functions(functions: list[Callable]) -> list[Callable]:
    def threaded(function: Callable) -> Callable:
        @wraps(function)
        async def call(*args, **kwargs):
            return await asyncio.to_thread(function, *args, **kwargs)

        return call

    return [threaded(function) for function in functions]
