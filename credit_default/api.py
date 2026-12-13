"""HTTP service:  uvicorn credit_default.api:app --port 8000   (model directory from $CREDIT_MODEL_DIR, default ./model)"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from . import __version__
from .model import Scorer
from .schema import BatchRequest, BatchResponse, Customer, Prediction

log = logging.getLogger("credit_default")


def create_app(model_dir: str | None = None) -> FastAPI:
    model_dir = model_dir or os.environ.get("CREDIT_MODEL_DIR", "model")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.scorer = Scorer(model_dir)
            log.info("loaded model %s", app.state.scorer.version)
        except Exception as exc:                      # keep the process up so /health can say why
            app.state.scorer = None
            app.state.load_error = repr(exc)
            log.error("model failed to load from %s: %s", model_dir, exc)
        yield

    app = FastAPI(title="Credit card default scoring", version=__version__, lifespan=lifespan)

    def scorer() -> Scorer:
        if app.state.scorer is None:
            raise HTTPException(503, f"model not loaded: {app.state.load_error}")
        return app.state.scorer

    @app.get("/health")
    def health():
        ok = app.state.scorer is not None
        body = {"status": "ok" if ok else "degraded", "service_version": __version__}
        if ok:
            body["model_version"] = app.state.scorer.version
        else:
            body["error"] = app.state.load_error
        return body

    @app.get("/model")
    def model_info():
        return scorer().metadata

    @app.post("/predict", response_model=Prediction)
    def predict(customer: Customer):
        return scorer().score([customer.model_dump()])[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(req: BatchRequest):
        return {"predictions": scorer().score([c.model_dump() for c in req.customers])}

    return app


app = create_app()
