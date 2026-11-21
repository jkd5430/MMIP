"""Uniform router interface: predict(turns, spotlight=False) -> {raw, latency_s, in_tokens, out_tokens, cost_twd}.

Backends
  a      Qwen2-VL-2B + detailed prompt (rules + schema + few-shot), free generation
  b      Qwen2-VL-2B + LoRA SFT adapter, short prompt
  c      Qwen2-VL-2B + detailed prompt + schema-constrained decoding (constrained.py)
  d      System One (TF-IDF + CLIP + logistic regression + regex slots)
  a_api  Gemini + detailed prompt (optional)
  c_api  Gemini + responseSchema constrained decoding (optional)
"""
from .common import api_cost_twd, energy_cost_twd
from .prompts import SYSTEM_PROMPT_A, SYSTEM_PROMPT_SFT

LOCAL_VLM = ('a', 'b', 'c')
ALL = ('a', 'b', 'c', 'd', 'a_api', 'c_api')


class VLMRouter:
    def __init__(self, args, mode, vlm=None):
        from .vlm import QwenVL
        self.args, self.mode = args, mode
        adapter = None
        if mode == 'b':
            adapter = args.output_dir / 'exp_b_sft' / 'adapter'
            if not adapter.exists():
                raise FileNotFoundError('Exp B adapter not found: run `python main.py train_b` first (%s)' % adapter)
        self.vlm = vlm or QwenVL(args, adapter=adapter)
        self.system = SYSTEM_PROMPT_SFT if mode == 'b' else SYSTEM_PROMPT_A
        self.factory = None
        if mode == 'c':
            from .constrained import Automaton, TokenVocab, TorchProcessor
            cache = args.root / 'data' / 'cache' / ('vocab_%s.json' % args.vlm.replace('/', '_'))
            vocab = TokenVocab.from_tokenizer(self.vlm.processor.tokenizer, str(cache))
            auto = Automaton()
            self.factory = lambda plen: TorchProcessor(vocab, plen, auto)

    def predict(self, turns, spotlight=False):
        r = self.vlm.generate(self.system, turns, max_new_tokens=self.args.max_new_tokens,
                              spotlight=spotlight, processor_factory=self.factory)
        r['cost_twd'] = energy_cost_twd(self.args, r['latency_s'])
        return r


class SystemOneRouter:
    def __init__(self, args, device=None):
        from .system_one import SystemOne
        path = args.output_dir / 'exp_d_system_one' / 'system_one.pkl'
        if not path.exists():
            raise FileNotFoundError('System One model not found: run `python main.py train_d` first (%s)' % path)
        self.args = args
        self.model = SystemOne.load(path, device or args.device)

    def predict(self, turns, spotlight=False):
        r = self.model.predict(turns)
        r['cost_twd'] = energy_cost_twd(self.args, r['latency_s'])
        return r


class APIRouter:
    def __init__(self, args, constrained):
        from .gemini import GeminiRouter
        self.inner = GeminiRouter(SYSTEM_PROMPT_A, constrained, args.max_images)

    def predict(self, turns, spotlight=False):
        r = self.inner.predict(turns, spotlight)
        r['cost_twd'] = api_cost_twd(r['in_tokens'], r['out_tokens'])
        return r


def make(args, name, shared_vlm=None, device=None):
    if name in LOCAL_VLM:
        return VLMRouter(args, name, vlm=shared_vlm if name != 'b' else None)
    if name == 'd':
        return SystemOneRouter(args, device)
    if name in ('a_api', 'c_api'):
        return APIRouter(args, constrained=name == 'c_api')
    raise ValueError(name)
