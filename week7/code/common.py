"""Shared helpers: IO, seeding, model loading, generation and GPU memory sampling."""
import csv
import importlib.metadata
import json
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'

LLM_DEFAULT = 'Qwen/Qwen2.5-1.5B-Instruct'
VLM_DEFAULTS = ['Qwen/Qwen2-VL-2B-Instruct', 'HuggingFaceTB/SmolVLM-500M-Instruct']
SMOKE_LLM = 'Qwen/Qwen2.5-0.5B-Instruct'
SMOKE_VLM = 'HuggingFaceTB/SmolVLM-256M-Instruct'


# ----------------------------------------------------------------------------- IO
def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    values = [v for v in values if v is not None]
    return float(sum(values) / len(values)) if values else None


# ----------------------------------------------------------------------------- setup
def environment(args):
    packages = {}
    for name in ['torch', 'torchvision', 'transformers', 'accelerate', 'peft', 'bitsandbytes',
                 'datasets', 'opencc-python-reimplemented', 'numpy', 'Pillow', 'matplotlib']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpu = None
    total = None
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        total = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 20, 1)
    return {'python': sys.version, 'executable': sys.executable, 'packages': packages,
            'device': str(args.device), 'cuda_available': torch.cuda.is_available(),
            'gpu': gpu, 'gpu_total_mib': total}


def setup(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.device == 'auto':
        args.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    else:
        args.device = torch.device(args.device)
    if args.device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use --device cpu')
    args.output_dir = Path(args.output_dir).resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    save_json(args.output_dir / 'environment.json', environment(args))
    print('Python:', sys.executable, '| device:', args.device, flush=True)


def compute_dtype(device):
    # RTX 2080 Ti (Turing) has no native bf16, so fp16 is the default precision on GPU.
    return torch.float16 if device.type == 'cuda' else torch.float32


def free_memory(*objects):
    for obj in objects:
        del obj
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- GPU memory
class GPUMonitor:
    """Samples GPU memory in a background thread while inference runs.

    allocated: memory held by PyTorch tensors of this process (torch.cuda.memory_allocated)
    reserved:  memory held by PyTorch's caching allocator (closer to nvidia-smi per-process)
    device_used: total used memory of the whole GPU (cudaMemGetInfo), includes other processes
    """

    def __init__(self, device, interval=0.02):
        self.device = device
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self.enabled = device.type == 'cuda'

    def _sample(self):
        free, total = torch.cuda.mem_get_info(self.device)
        self.samples.append((torch.cuda.memory_allocated(self.device),
                             torch.cuda.memory_reserved(self.device), total - free))

    def _loop(self):
        while not self._stop.is_set():
            self._sample()
            time.sleep(self.interval)

    def __enter__(self):
        if self.enabled:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if self.enabled:
            self._stop.set()
            self._thread.join()
            torch.cuda.synchronize(self.device)
            self._sample()

    def summary(self):
        if not self.enabled or not self.samples:
            return {'gpu_monitor': 'disabled (CPU run)'}
        mib = 2 ** 20
        arr = np.array(self.samples, dtype=np.float64) / mib
        return {
            'samples': len(self.samples),
            'interval_s': self.interval,
            'avg_allocated_mib': round(float(arr[:, 0].mean()), 1),
            'avg_reserved_mib': round(float(arr[:, 1].mean()), 1),
            'avg_device_used_mib': round(float(arr[:, 2].mean()), 1),
            'peak_allocated_mib': round(torch.cuda.max_memory_allocated(self.device) / mib, 1),
            'peak_reserved_mib': round(torch.cuda.max_memory_reserved(self.device) / mib, 1),
        }


def weights_mib(model):
    total = 0
    for p in model.parameters():
        total += p.numel() * p.element_size()
    for b in model.buffers():
        total += b.numel() * b.element_size()
    return round(total / 2 ** 20, 1)


# ----------------------------------------------------------------------------- LLM
def load_llm(name, precision, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {}
    if precision in ('int8', 'nf4'):
        if device.type != 'cuda':
            raise RuntimeError('bitsandbytes int8/nf4 requires a CUDA GPU')
        from transformers import BitsAndBytesConfig
        if precision == 'int8':
            kwargs['quantization_config'] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            kwargs['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16)
        kwargs['device_map'] = {'': device.index or 0}
        kwargs['torch_dtype'] = torch.float16
    elif precision == 'fp16':
        kwargs['torch_dtype'] = torch.float16 if device.type == 'cuda' else torch.float32
    elif precision == 'fp32':
        kwargs['torch_dtype'] = torch.float32
    else:
        raise ValueError(precision)
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    if 'device_map' not in kwargs:
        model.to(device)
    model.eval()
    return tokenizer, model


def model_device(model):
    return next(model.parameters()).device


@torch.no_grad()
def chat_generate(tokenizer, model, messages, max_new_tokens=256):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors='pt').to(model_device(model))
    start = time.perf_counter()
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                            temperature=None, top_p=None, top_k=None,
                            pad_token_id=tokenizer.pad_token_id)
    if model_device(model).type == 'cuda':
        torch.cuda.synchronize()
    latency = time.perf_counter() - start
    new = output[0, inputs['input_ids'].shape[1]:]
    return tokenizer.decode(new, skip_special_tokens=True).strip(), int(new.numel()), latency


# ----------------------------------------------------------------------------- VLM
def vlm_kind(model_or_config):
    config = getattr(model_or_config, 'config', model_or_config)
    return getattr(config, 'model_type', '')


def load_vlm(name, device, dtype=None):
    from transformers import AutoModelForVision2Seq, AutoProcessor
    if isinstance(dtype, str):
        dtype = torch.float32 if dtype == 'fp32' or device.type != 'cuda' else torch.float16
    dtype = dtype or compute_dtype(device)
    kwargs = {}
    if 'qwen2-vl' in name.lower():
        # Bound the number of visual tokens so a 2080 Ti (11 GB) stays comfortable.
        kwargs = {'min_pixels': 128 * 28 * 28, 'max_pixels': 512 * 28 * 28}
    processor = AutoProcessor.from_pretrained(name, **kwargs)
    image_processor = getattr(processor, 'image_processor', None)
    if image_processor is not None and hasattr(image_processor, 'do_image_splitting'):
        image_processor.do_image_splitting = False  # SmolVLM: one 512px view instead of many tiles
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    model = AutoModelForVision2Seq.from_pretrained(name, torch_dtype=dtype)
    model.to(device)
    model.eval()
    return processor, model


def vlm_inputs(processor, model, image, question, answer=None):
    content = [{'type': 'image'}, {'type': 'text', 'text': question}]
    messages = [{'role': 'user', 'content': content}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    text = prompt
    if answer is not None:
        full = processor.apply_chat_template(
            messages + [{'role': 'assistant', 'content': [{'type': 'text', 'text': answer}]}],
            add_generation_prompt=False)
        text = full if full.startswith(prompt) else prompt + answer
    images = [[image]] if vlm_kind(model) == 'idefics3' else [image]
    inputs = processor(text=[text], images=images, return_tensors='pt')
    return prompt, text, inputs


def to_device(inputs, device, dtype):
    out = {}
    for key, value in inputs.items():
        if torch.is_tensor(value):
            value = value.to(device)
            if value.is_floating_point():
                value = value.to(dtype)
        out[key] = value
    return out


@torch.no_grad()
def vlm_generate(processor, model, image, question, max_new_tokens=128):
    device = model_device(model)
    dtype = model.get_input_embeddings().weight.dtype
    _, _, inputs = vlm_inputs(processor, model, image, question)
    inputs = to_device(inputs, device, dtype)
    start = time.perf_counter()
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                            temperature=None, top_p=None, top_k=None)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    latency = time.perf_counter() - start
    new = output[0, inputs['input_ids'].shape[1]:]
    tokenizer = getattr(processor, 'tokenizer', processor)
    return tokenizer.decode(new, skip_special_tokens=True).strip(), int(new.numel()), latency


def short_name(model_name):
    return model_name.split('/')[-1]
