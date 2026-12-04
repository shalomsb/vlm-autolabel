from .base import Detection, Sam2Backend, Sam3Backend


def make_sam3(cfg) -> Sam3Backend:
    if cfg.backend == "mock":
        from .mock import MockSam3
        return MockSam3(score_threshold=cfg.score_threshold)
    if cfg.backend == "ensemble":
        from .sam3_triton import Sam3TritonEnsemble
        if cfg.model_name == "sam3_autolabel_bls":
            cfg = cfg.model_copy(update={"model_name": "sam3_1008_ensemble"})
        return Sam3TritonEnsemble(cfg)
    from .sam3_triton import Sam3TritonBLS
    return Sam3TritonBLS(cfg)


def make_sam2(cfg) -> Sam2Backend | None:
    if not cfg.enabled:
        return None
    if cfg.backend == "mock":
        from .mock import MockSam2
        return MockSam2(cfg.crop_margin, cfg.min_crop_px)
    from .sam2_triton import Sam2Triton
    return Sam2Triton(cfg)


__all__ = ["Detection", "Sam2Backend", "Sam3Backend", "make_sam2", "make_sam3"]
