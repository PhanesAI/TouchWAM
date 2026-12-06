"""Client-side toolkit for talking to an TouchWAM policy server.

You do **not** need to know anything about the server — its model,
preprocessing, multi-view composition, or checkpoint. Just speak the WebSocket
protocol: send raw camera frames + the prompt the model should see, get an
action back already in physical units. The server does the rest — except prompt
formatting: it forwards ``prompt`` verbatim, so wrap it in your benchmark's
template first.

Quick start::

    from benchmarks.utils import WSPolicyClient, build_payload, encode_numpy_b64, ServerError

    with WSPolicyClient("ws://<host>:8848") as client:
        client.ping()                       # verify the server is up (raises if unreachable)
        client.reset()                      # call once at the start of every episode
        for rgb_frame, proprio in robot_loop():          # rgb_frame: HxWx3 RGB uint8
            payload = build_payload(
                head=encode_numpy_b64(rgb_frame),        # head_camera is REQUIRED
                # left_wrist=..., right_wrist=...,        # optional; server black-fills if absent
                prompt="pick up the bottle",             # sent verbatim; wrap it in your template first
                state=list(proprio),                     # optional; required for proprio checkpoints
            )
            try:
                action = client.predict(payload)["action"]   # physical units, feed to controller
            except ServerError as e:
                ...                                       # e.status / e.code / e.message

Public surface — the only names you need:

    WSPolicyClient        one persistent WS connection: ``predict`` / ``reset`` / ``ping``
    build_payload         assemble the obs message
    encode_numpy_b64      HxWx3 RGB uint8 array  -> lossless base64 PNG
    resize_for_lshape_slot  reproduce a training reader's LANCZOS tile resize
    encode_path_b64       JPEG/PNG file path     -> base64
    ServerError           structured server error (``.status`` / ``.code`` / ``.message``)

Minimal deps: ``numpy``, ``Pillow``, ``websockets`` (``opencv-python`` only if you
decode camera frames yourself). Full step-by-step guide: ``benchmarks/README.md``.
The wire contract (message types) lives in ``benchmarks/utils/transport.py``
(client mirror; the server-side source of truth is ``touchwam/serving/server.py``).
"""

from importlib import import_module

_EXPORT_MODULES = {
    "ServerError": "benchmarks.utils.client",
    "build_payload": "benchmarks.utils.client",
    "encode_numpy_b64": "benchmarks.utils.client",
    "encode_path_b64": "benchmarks.utils.client",
    "resize_for_lshape_slot": "benchmarks.utils.client",
    "server_error_from_body": "benchmarks.utils.client",
    "WSPolicyClient": "benchmarks.utils.transport",
}


def __getattr__(name):
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORT_MODULES))


__all__ = [
    "ServerError",
    "WSPolicyClient",
    "build_payload",
    "encode_numpy_b64",
    "encode_path_b64",
    "resize_for_lshape_slot",
    "server_error_from_body",
]
