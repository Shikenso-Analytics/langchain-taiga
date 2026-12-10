"""FastMCP factory for langchain-taiga.

Two consumers:

- ``mcp_server.py`` (stdio) imports the module-level ``mcp`` singleton.
- ``remote_server.py`` (HTTP+OAuth) calls
  ``make_mcp(auth=provider, lifespan=..., host=..., port=...,
  streamable_http_path="/mcp")`` to build a fresh instance with the OAuth
  provider attached at construction time. This is **mandatory** because
  FastMCP auto-mounts OAuth + discovery routes when the underlying ASGI app
  is built — setting ``.auth`` after construction is too late.

Transport details (fastmcp 4): ``FastMCP.__init__`` takes ``auth=`` and
``lifespan=`` but no transport settings, so the factory stashes ``host``,
``port`` and ``streamable_http_path`` as plain attributes on the returned
instance. ``remote_server.py`` reads them back and passes them to
``run_async``, which forwards its keyword arguments to ``run_http_async`` and
on to ``http_app``.
"""

from __future__ import annotations

import importlib
from importlib import metadata
from typing import Any, Optional

from fastmcp import FastMCP

try:
    __version__ = metadata.version("langchain-taiga")
except metadata.PackageNotFoundError:
    __version__ = "0.0.0"


def make_mcp(
    *,
    auth: Any = None,
    lifespan: Any = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    streamable_http_path: str = "/mcp",
) -> FastMCP:
    """Construct a fresh FastMCP with all langchain-taiga tools registered.

    Args:
        auth: ``OAuthProvider``, ``TokenVerifier``, or ``None``. Triggers
            FastMCP's auto-mount of OAuth + discovery routes when non-None.
        lifespan: async context manager wired into the underlying ASGI app.
            Used by remote_server.py for cleanup-loop start/stop.
        host: bind host for streamable-http transport. Stashed on the
            instance for ``remote_server.py``'s ``run_async(host=...)`` call.
        port: bind port for streamable-http transport. Same stashing
            semantics as ``host``.
        streamable_http_path: URL path for the MCP-protocol endpoint.
            Defaults to ``"/mcp"`` so OAuth + well-known routes mount at
            root (RFC 8414 §3.1) and protocol traffic lives under
            ``/mcp/...``. Stashed on the instance for
            ``run_async(path=...)``.

    Storing host/port/path as attributes — instead of passing to the
    constructor — avoids constructor-time transport DeprecationWarnings. The contract
    for ``auth=`` and ``lifespan=`` is enforced by ``pyproject.toml``'s
    ``fastmcp = ">=4.1.6,<5.0.0"`` pin; if a future patch within the pin
    range removes either kwarg, the build fails loud with a TypeError.
    """
    init_kwargs: dict[str, Any] = {
        "name": "langchain-taiga",
        "version": __version__ or "0.0.0",
        "instructions": (
            "MCP server that surfaces Taiga project management tools from the "
            "langchain-taiga package."
        ),
    }
    if auth is not None:
        init_kwargs["auth"] = auth
    if lifespan is not None:
        init_kwargs["lifespan"] = lifespan

    mcp_instance = FastMCP(**init_kwargs)
    # Stash transport details for ``remote_server.py``'s ``run_async`` call.
    mcp_instance.streamable_http_path = streamable_http_path
    if host is not None:
        mcp_instance.streamable_http_host = host
    if port is not None:
        mcp_instance.streamable_http_port = port

    # Register tools against this specific instance. ``_register_mcp_tools``
    # is idempotent per-instance (tracks via ``id()``).
    from langchain_taiga.tools.taiga_tools import _register_mcp_tools

    _register_mcp_tools(mcp_instance)

    # Delete with a confirmation dialog: MCP-only, see langchain_taiga.delete_entity.
    from langchain_taiga import delete_entity

    delete_entity.mount(mcp_instance)

    # In-chat drop zone, only with the ``[apps]`` extra (prefab-ui) installed.
    try:
        file_upload = importlib.import_module("langchain_taiga.file_upload")
    except ImportError:
        pass
    else:
        file_upload.mount(mcp_instance)
    return mcp_instance


# Module-level singleton — used by stdio entry, by the LangChain Toolkit, and
# by every existing test that does ``from langchain_taiga.mcp import mcp``.
mcp = make_mcp()
