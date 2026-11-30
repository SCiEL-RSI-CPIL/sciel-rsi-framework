"""Several subscription providers behind one generate() contract: each call goes to the provider of its model.

The engine draws a model for every call from the combined weights and journals the draw with its propensity, so a
run learns which backbone helps where. A usage limit on one provider takes its models out of the draw until the
limit resets: the limited call still fails and its wave is recovered as usual, but without a retry-after, so the run
goes on with the other providers instead of waiting. Only when every provider is limited does the run wait.
"""

from __future__ import annotations

import time

from .errors import LLMError, llm_error_metadata

PROVIDERS = ('claude_code', 'codex_responses')
LIMIT_WAIT = 900.0
# Provider name -> unix time its usage window resets. Kept by the process: after a failure the supervisor builds a
# new engine in the same process, and that engine must still leave the limited provider out.
_LIMITED: dict[str, float] = {}


def _validate_provider(llm: dict) -> dict:
    if llm['provider'] == 'claude_code':
        from .claude_code import validate_config
    else:
        from .codex import validate_config
    return validate_config(dict(llm))


def validate_config(llm: dict) -> dict:
    providers = llm.get('providers')
    if (type(providers) is not list or len(providers) < 2
            or any(type(p) is not dict or p.get('provider') not in PROVIDERS for p in providers)):
        raise ValueError('llm.providers must list two or more claude_code or codex_responses configs')
    providers = [_validate_provider(p) for p in providers]
    models = [m for p in providers for m in p['models']]
    if len(models) != len(set(models)):
        raise ValueError('a model may belong to one provider only')
    # Neither provider sends a sampling temperature (the Claude Code CLI has no such option).
    capabilities = {m: {'temperature': False} for m in models}
    return {**llm, 'providers': providers, 'models': models, 'model_capabilities': capabilities}


class MixedLLM:
    def __init__(self, cfg: dict, build):
        cfg = validate_config(cfg)
        self._providers = [(p['provider'], build(p)) for p in cfg['providers']]
        self._owner = {m: (name, llm) for name, llm in self._providers for m in llm.models}
        self._weight = {m: w for _, llm in self._providers for m, w in zip(llm.models, llm.weights)}
        self.models = list(self._owner)
        self.model_capabilities = cfg['model_capabilities']
        self.max_tokens = cfg.get('max_tokens', 32000)
        self.temperature = None

    def _open(self, model: str) -> bool:
        return _LIMITED.get(self._owner[model][0], 0.0) <= time.time()

    @property
    def weights(self) -> list:
        """The draw weights now: a limited provider's models weigh nothing until its window resets."""
        open_models = [m for m in self.models if self._open(m)] or self.models
        return [self._weight[m] if m in open_models else 0.0 for m in self.models]

    def choose_model(self, rng) -> str:
        return rng.choices(self.models, weights=self.weights, k=1)[0]

    def request_metadata(self, prompt, model, temperature=None, **options):
        prepare = getattr(self._owner[model][1], 'request_metadata', None)
        return prepare(prompt, model, temperature, **options) if callable(prepare) else None

    def generate(self, prompt, model, temperature=None, **options):
        name, llm = self._owner[model]
        try:
            return llm.generate(prompt, model, temperature, **options)
        except LLMError as error:
            details = llm_error_metadata(error)
            if details.get('http_status') != 429:
                raise
            _LIMITED[name] = time.time() + details.get('retry_after_seconds', LIMIT_WAIT)
            if not any(self._open(m) for m in self.models):
                raise
            # Without its retry-after the failure does not pause the run; the next draws skip this provider.
            failure = LLMError()
            failure._metadata = {k: v for k, v in error.metadata.items()
                                 if k not in ('retry_after_seconds', 'retry_after_clamped')}
            raise failure from None
