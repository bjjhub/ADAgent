"""Production ASGI entrypoint for the GPU node."""

from remote_runtime.server import create_app


app = create_app()
