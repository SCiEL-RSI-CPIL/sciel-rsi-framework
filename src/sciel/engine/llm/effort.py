"""A model id may name a reasoning effort after '@' ('gpt-6.2-sol@high'): one arm of the run's model decision, so the
run learns when deeper reasoning pays (engine/model_choice.py)."""


def split(model: str, default):
    """The provider's model and the effort the id names, else the configured one."""
    base, separator, effort = model.partition('@')
    return base, effort if separator else default


def check(models, efforts) -> None:
    for model in models:
        base, effort = split(model, None)
        if not base or (effort is not None and effort not in efforts):
            raise ValueError(f'model {model!r} names an effort outside {tuple(e for e in efforts if e)}')
