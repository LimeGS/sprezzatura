"""Optional built frontend, with API errors kept out of the SPA fallback."""

from pathlib import Path

from fastapi import FastAPI
from starlette.exceptions import HTTPException
from starlette.staticfiles import StaticFiles


class _WebFiles(StaticFiles):
    async def get_response(self, path, scope):
        relative = Path(path)
        root = Path(self.directory).resolve()
        target = (root / relative).resolve()
        if (
            any(part.startswith(".") for part in relative.parts)
            or not target.is_relative_to(root)
            or relative.parts[:1] == ("v1",)
        ):
            raise HTTPException(404)
        if target.is_file():
            return await super().get_response(path, scope)
        if relative.suffix or relative.parts[:1] == ("assets",):
            raise HTTPException(404)
        return await super().get_response("index.html", scope)


def mount_web(app: FastAPI, root: Path) -> None:
    root = root.expanduser().resolve()
    index = root / "index.html"
    if not index.is_file() or not index.resolve().is_relative_to(root):
        raise ValueError(f"Built frontend index.html missing from {root}; run npm run build")
    # Router defaults run only after backend method matching (including 405s).
    app.router.default = _WebFiles(directory=root)
