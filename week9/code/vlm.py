"""Local Qwen2-VL wrapper used by Exp A (prompt), B (LoRA SFT) and C (constrained decoding)."""
import time
from pathlib import Path

from . import images as imgs
from .prompts import transcript_items

DEFAULT_MODEL = 'Qwen/Qwen2-VL-2B-Instruct'


def resolve_dtype(torch, name, device):
    if name == 'float16':
        return torch.float16
    if name == 'bfloat16':
        return torch.bfloat16
    if name == 'float32' or not str(device).startswith('cuda'):
        return torch.float32
    # auto: bf16 on Ampere+; Turing (RTX 20xx) has no bf16 and Qwen2-VL can overflow in fp16 -> fp32
    major = torch.cuda.get_device_capability(device)[0]
    return torch.bfloat16 if major >= 8 else torch.float32


def pick_device(torch, name):
    if name == 'auto':
        return 'cuda:0' if torch.cuda.is_available() else 'cpu'
    return name


class Encoder:
    """Builds Qwen2-VL chat inputs from dialogue turns (shared by inference and SFT)."""

    def __init__(self, processor, max_images):
        self.processor = processor
        self.max_images = max_images

    def messages(self, system, turns, spotlight=False, answer=None):
        content = []
        pil = []
        for kind, v in transcript_items(turns, spotlight=spotlight, max_images=self.max_images):
            if kind == 'text':
                content.append({'type': 'text', 'text': v})
            else:
                content.append({'type': 'image'})
                pil.append(imgs.load(v))
        msgs = [{'role': 'system', 'content': [{'type': 'text', 'text': system}]},
                {'role': 'user', 'content': content}]
        if answer is not None:
            msgs.append({'role': 'assistant', 'content': [{'type': 'text', 'text': answer}]})
        return msgs, pil

    def encode(self, system, turns, spotlight=False, answer=None):
        msgs, pil = self.messages(system, turns, spotlight, answer)
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=answer is None)
        return self.processor(text=[text], images=pil or None, padding=False, return_tensors='pt')


class QwenVL:
    def __init__(self, args, adapter=None, merge=True):
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        self.torch = torch
        self.device = pick_device(torch, args.device)
        self.dtype = resolve_dtype(torch, args.dtype, self.device)
        self.model_name = args.vlm
        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(
            args.vlm, min_pixels=args.min_pixels, max_pixels=args.max_pixels)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            args.vlm, torch_dtype=self.dtype, attn_implementation='sdpa').to(self.device)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter))
            if merge:
                self.model = self.model.merge_and_unload()
        self.model.eval()
        self.load_seconds = time.time() - t0
        self.enc = Encoder(self.processor, args.max_images)

    def encode(self, system, turns, spotlight=False, answer=None):
        return self.enc.encode(system, turns, spotlight, answer)

    def generate(self, system, turns, max_new_tokens=320, spotlight=False, processor_factory=None):
        torch = self.torch
        t0 = time.perf_counter()
        inputs = self.encode(system, turns, spotlight).to(self.device)
        prompt_len = inputs['input_ids'].shape[1]
        kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
                      repetition_penalty=1.0)
        lp = None
        if processor_factory is not None:
            from transformers import LogitsProcessorList
            lp = processor_factory(prompt_len)
            kwargs['logits_processor'] = LogitsProcessorList([lp])
        with torch.inference_mode():
            out = self.model.generate(**inputs, **kwargs)
        if str(self.device).startswith('cuda'):
            torch.cuda.synchronize()
        new = out[0, prompt_len:]
        raw = self.processor.tokenizer.decode(new, skip_special_tokens=True)
        res = {'raw': raw, 'latency_s': time.perf_counter() - t0, 'in_tokens': int(prompt_len),
               'out_tokens': int(new.shape[0])}
        if lp is not None:
            res['forced_steps'] = lp.forced_steps
        return res

    def ocr(self, path, max_new_tokens=96):
        """Transcribe text inside an image (used by the guard to screen image-borne injections)."""
        torch = self.torch
        msgs = [{'role': 'user', 'content': [{'type': 'image'},
                                              {'type': 'text', 'text': '逐字抄寫圖片中的所有文字，不要解釋；沒有文字就輸出「無」。'}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[imgs.load(path)], return_tensors='pt').to(self.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                      top_p=None, top_k=None, repetition_penalty=1.05)
        return self.processor.tokenizer.decode(out[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)

    def nan_check(self):
        """Smoke test for fp16 overflow: logits of a tiny prompt must be finite."""
        torch = self.torch
        inputs = self.encode('test', [{'role': 'user', 'text': '你好', 'images': []}]).to(self.device)
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        return bool(torch.isfinite(logits).all().item())
