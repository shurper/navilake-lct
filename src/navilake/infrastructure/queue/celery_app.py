from __future__ import annotations

from celery import Celery

celery_app = Celery("navilake")


def configure_celery_app(app: Celery, *, options: dict[str, object]) -> None:
    app.conf.update(options)
    if not getattr(app, "_navilake_tasks_configured", False):
        # Force immediate import so producers can resolve tasks without running a worker
        app.autodiscover_tasks(packages=["navilake.workers"], force=True)
        app._navilake_tasks_configured = True
