__all__ = [
    "load_minivision",
    "caption",
    "vqa",
    "explain",
    "analyze_emotion",
    "predict_accident_risk",
]


def __getattr__(name):
    if name in __all__:
        from . import api

        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
