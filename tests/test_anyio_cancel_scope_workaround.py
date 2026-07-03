"""Pin the anyio cancel-scope exception-handler workaround in app.py.

Background: mcp.client.stdio's internal anyio TaskGroup can raise
``RuntimeError: Attempted to exit cancel scope in a different task`` during
async-generator GC teardown on Python >=3.13 + anyio 4. app.py installs a
loop-level exception handler (``_odysseus_exception_handler``, wired up by
``_install_anyio_workaround``) that swallows exactly that error and delegates
everything else to the previously-installed handler.

The original implementation overloaded ``None`` as both "not installed yet"
*and* the asyncio-default handler, so a second install on the same loop
captured our own handler as the "original" and any non-anyio loop exception
recursed forever (RecursionError). These tests pin:
  * the anyio error is suppressed (both message variants),
  * unrelated errors are chained through to the prior handler,
  * repeated installs never capture our own handler (no recursion),
  * a handler installed by a third party after ours is preserved in the chain.

Like test_diffusion_server_security.py, the helpers are AST-extracted from
app.py so the test never imports the module (which would pull in the whole
RAG / routes / services startup chain). A renamed or removed helper fails
loudly in ``_load_helpers``.
"""

import ast
import asyncio
import logging
from pathlib import Path

import pytest


_APP = Path(__file__).resolve().parent.parent / "app.py"

_EXPECTED_NAMES = (
    "_ORIGINAL_EXCEPTION_HANDLER",
    "_HANDLER_INSTALLED",
    "_odysseus_exception_handler",
    "_install_anyio_workaround",
)

_ANYIO_ERRORS = (
    RuntimeError("Attempted to exit cancel scope in a different task than it was entered in"),
    RuntimeError("attempted to exit cancel scope in a different task"),
)


def _load_helpers():
    """Extract the cancel-scope workaround helpers from app.py via AST so the
    test exercises the production code without importing the module (which would
    run the full application startup chain). Only the named top-level
    definitions are compiled into a fresh namespace; everything else — including
    the heavy imports — is left out."""
    tree = ast.parse(_APP.read_text(encoding="utf-8"))
    wanted: dict = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _EXPECTED_NAMES:
            wanted[node.name] = node
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in _EXPECTED_NAMES:
                    wanted[target.id] = node

    missing = [name for name in _EXPECTED_NAMES if name not in wanted]
    assert not missing, f"app.py is missing expected helpers: {missing}"

    module = ast.Module(body=[wanted[name] for name in _EXPECTED_NAMES], type_ignores=[])
    ast.fix_missing_locations(module)
    ns: dict = {"logging": logging}
    exec(compile(module, str(_APP), "exec"), ns)
    return ns


@pytest.fixture
def loop():
    lp = asyncio.new_event_loop()
    try:
        yield lp
    finally:
        lp.close()


def test_load_helpers_finds_all_expected_symbols():
    ns = _load_helpers()
    for name in _EXPECTED_NAMES:
        assert name in ns


def test_suppresses_both_anyio_message_variants(loop):
    ns = _load_helpers()
    seen = []
    loop.set_exception_handler(lambda lp, ctx: seen.append(ctx))
    ns["_install_anyio_workaround"](loop)  # prior handler becomes the "original"

    for exc in _ANYIO_ERRORS:
        loop.call_exception_handler({"message": str(exc), "exception": exc})

    assert seen == [], "anyio cancel-scope errors must be swallowed, not chained"


def test_unrelated_errors_chain_to_prior_handler(loop):
    ns = _load_helpers()
    seen = []
    loop.set_exception_handler(lambda lp, ctx: seen.append(ctx))
    ns["_install_anyio_workaround"](loop)

    ctx = {"message": "boom", "exception": ValueError("nope")}
    loop.call_exception_handler(ctx)

    assert seen == [ctx], "non-anyio errors must reach the original handler"


def test_repeated_install_never_captures_self_and_does_not_recurse(loop):
    """The core regression: installing twice on the same loop must not capture
    our own handler as the 'original', which previously caused infinite
    recursion on any non-anyio loop exception."""
    ns = _load_helpers()
    ns["_install_anyio_workaround"](loop)
    ns["_install_anyio_workaround"](loop)
    ns["_install_anyio_workaround"](loop)

    # Rebound module globals live in the exec namespace after the global stmt.
    assert ns["_ORIGINAL_EXCEPTION_HANDLER"] is not ns["_odysseus_exception_handler"]
    assert loop.get_exception_handler() is ns["_odysseus_exception_handler"]

    # Would raise RecursionError under the old code; default handler just logs.
    loop.call_exception_handler({"message": "real", "exception": ValueError("x")})


def test_idempotent_when_our_handler_is_already_current(loop):
    ns = _load_helpers()
    ns["_install_anyio_workaround"](loop)
    original_after_first = ns["_ORIGINAL_EXCEPTION_HANDLER"]

    ns["_install_anyio_workaround"](loop)

    assert ns["_ORIGINAL_EXCEPTION_HANDLER"] is original_after_first
    assert loop.get_exception_handler() is ns["_odysseus_exception_handler"]


def test_third_party_handler_installed_after_ours_is_preserved(loop):
    ns = _load_helpers()
    ns["_install_anyio_workaround"](loop)

    seen = []
    loop.set_exception_handler(lambda lp, ctx: seen.append(ctx))  # third party overrides
    ns["_install_anyio_workaround"](loop)  # we reclaim, keeping theirs in the chain

    assert loop.get_exception_handler() is ns["_odysseus_exception_handler"]
    ctx = {"message": "real", "exception": ValueError("z")}
    loop.call_exception_handler(ctx)
    assert seen == [ctx], "handler installed after ours must stay in the fall-through chain"
