"""HTTP helpers shared by the live gateway and local run browser."""

from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlparse

from aiohttp import web


def loopback_host(host):
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def access_error(request: web.Request, *, local_only: bool = False):
    """Prevent cross-origin controls and DNS rebinding of unauthenticated local UIs."""
    if local_only and not loopback_host(urlparse("//" + request.host).hostname):
        return web.json_response({"error": "Local access only"}, status=403)
    origin = request.headers.get("Origin")
    if request.method == "POST" and origin and urlparse(origin).netloc != request.host:
        return web.json_response({"error": "Cross-origin controls are not allowed"}, status=403)
    return None


async def json_object(request: web.Request) -> dict:
    value = await request.json()
    if not isinstance(value, dict):
        raise ValueError("Request body must be a JSON object")
    return value


def add_dashboard(app: web.Application, static_dir=None) -> None:
    static = (
        Path(static_dir) if static_dir else Path(__file__).resolve().parents[2] / "web" / "dist"
    )
    if (static / "assets").is_dir():
        app.router.add_static("/assets/", static / "assets", follow_symlinks=False)

    async def index(request):
        if (static / "index.html").is_file():
            return web.FileResponse(static / "index.html")
        return web.Response(
            text="Dashboard assets missing. Run: npm --prefix web ci && npm --prefix web run build",
            status=503,
        )

    app.router.add_get("/", index)
