"""两个请求的受控调度实验。仅限制 KV 预算，不代表限制整个 GPU 显存。"""
import argparse
import csv
import json
import platform
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Request:
    name: str
    prompt: list
    output_limit: int
    arrival_ms: float
    reservation: int
    history: list = field(default_factory=list)
    generated: list = field(default_factory=list)
    cache: object = None
    logits: object = None
    resident: bool = False
    arrived: bool = False
    done: bool = False
    first_ms: object = None
    finish_ms: object = None
    admitted_ms: object = None
    token_times: list = field(default_factory=list)
    preemptions: int = 0
    recovery_ms: float = 0.0
    service_ms: float = 0.0
    evicted: bool = False
    expected: object = None
    matches: list = field(default_factory=list)

    def __post_init__(self):
        self.history = list(self.prompt)


def cache_bytes(cache):
    import torch
    if cache is None:
        return 0
    tensors = []
    if hasattr(cache, 'layers'):
        for layer in cache.layers:
            for name in ('keys', 'values'):
                value = getattr(layer, name, None)
                if isinstance(value, torch.Tensor):
                    tensors.append(value)
    elif hasattr(cache, 'key_cache'):
        tensors.extend(cache.key_cache)
        tensors.extend(cache.value_cache)
    elif isinstance(cache, (tuple, list)):
        for layer in cache:
            tensors.extend(t for t in layer if isinstance(t, torch.Tensor))
    if not tensors:
        raise RuntimeError('无法识别 KV 缓存，请检查 Transformers 版本。')
    return sum(t.numel() * t.element_size() for t in tensors)


class GPUBackend:
    def __init__(self, model):
        import torch
        self.torch = torch
        self.model = model

    def sync(self):
        self.torch.cuda.synchronize()

    def forward(self, ids, cache=None):
        torch = self.torch
        with torch.inference_mode():
            inputs = torch.tensor([ids], dtype=torch.long, device='cuda')
            output = self.model(input_ids=inputs, past_key_values=cache,
                                use_cache=True)
            return output.logits[:, -1, :].clone(), output.past_key_values

    def prepare(self, r):
        self.sync()
        start = time.perf_counter()
        r.logits, r.cache = self.forward(r.history)
        self.sync()
        return (time.perf_counter() - start) * 1000

    def select(self, r):
        return r.logits.argmax(dim=-1).item()

    def advance(self, r, token):
        r.logits, r.cache = self.forward([token], r.cache)
        self.sync()

    def drop(self, r):
        self.sync()
        kv = cache_bytes(r.cache)
        before = self.torch.cuda.memory_allocated()
        r.cache = None
        r.logits = None
        self.sync()
        after = self.torch.cuda.memory_allocated()
        return kv, before - after

    def kv(self, requests):
        return sum(cache_bytes(r.cache) for r in requests)


def run_policy(backend, requests, budget, policy, repeat,
               clock=time.perf_counter, sleep=time.sleep, protect_tokens=0):
    """Serial controlled policies; optionally protect A after cache recovery."""
    if protect_tokens < 0:
        raise ValueError('protect_tokens must be nonnegative')
    events = []
    protected_request = None
    protection_remaining = 0
    origin = clock()
    now = lambda: (clock() - origin) * 1000

    def log(kind, r=None, **extra):
        events.append(dict(policy=policy, repeat=repeat, event=kind,
                           request_id=r.name if r else '', time_ms=now(),
                           **extra))

    while not all(r.done for r in requests):
        for r in requests:
            if not r.arrived and now() >= r.arrival_ms:
                r.arrived = True
                log('arrival_observed', r, scheduled_arrival_ms=r.arrival_ms)

        ready = [r for r in requests if r.arrived and not r.done]
        if not ready:
            delay = min(r.arrival_ms for r in requests if not r.done) - now()
            sleep(max(0, min(delay / 1000, 0.01)))
            continue
        # Short streams are prioritized, except during an active recovery window.
        if policy == 'short_first' or policy.startswith('protected_'):
            ready.sort(key=lambda r: (r.name == 'A', r.arrival_ms))
        else:
            ready.sort(key=lambda r: r.arrival_ms)
        r = ready[0]
        if protection_remaining > 0 and any(candidate is protected_request for candidate in ready):
            r = protected_request

        if not r.resident:
            used = sum(x.reservation for x in requests if x.resident)
            if used + r.reservation > budget:
                victims = [x for x in requests if x.resident and x is not r]
                for victim in victims:
                    begin = now()
                    victim.expected = backend.select(victim)
                    kv, released = backend.drop(victim)
                    victim.resident = False
                    victim.evicted = True
                    victim.preemptions += 1
                    log('preempt', victim, kv_bytes=kv,
                        released_allocated_bytes=released,
                        preempt_operation_ms=now() - begin)
                    used -= victim.reservation
                    if used + r.reservation <= budget:
                        break
            if used + r.reservation > budget:
                raise RuntimeError('请求无法放入 KV 预算。')
            r.resident = True
            if r.admitted_ms is None:
                r.admitted_ms = now()
            log('admit' if not r.evicted else 'resume', r,
                reserved_kv_bytes=r.reservation)

        step_start = now()
        if r.cache is None:
            duration = backend.prepare(r)
            if r.evicted:
                match = backend.select(r) == r.expected
                r.matches.append(match)
                r.recovery_ms += duration
                log('recovery', r, recovery_ms=duration,
                    next_token_match=match, context_tokens=len(r.history))
                r.evicted = False
                if r.name == 'A' and protect_tokens:
                    protected_request = r
                    protection_remaining = min(protect_tokens, r.output_limit - len(r.generated))
                    log('protection_start', r, protected_tokens=protection_remaining,
                        generated=len(r.generated))
            else:
                log('prefill', r, prefill_ms=duration)

        token = backend.select(r)
        r.generated.append(token)
        r.history.append(token)
        emitted = now()
        r.token_times.append(emitted)
        if r.first_ms is None:
            r.first_ms = emitted
        log('token', r, token_id=token, generated=len(r.generated))
        if r is protected_request and protection_remaining > 0:
            protection_remaining -= 1
            if protection_remaining == 0:
                log('protection_end', r, generated=len(r.generated))
                protected_request = None

        if len(r.generated) == r.output_limit:
            # 最后一个 token 已发出，不再额外前向计算。
            backend.drop(r)
            r.resident = False
            r.done = True
            r.finish_ms = now()
            log('complete', r)
        else:
            # 保持非终止请求的 cache 与 history 对齐，便于完整重算。
            backend.advance(r, token)
        r.service_ms += now() - step_start
        actual_kv = backend.kv(requests)
        if actual_kv > budget:
            raise RuntimeError('实际 KV 大小超过预算，检查模型配置或估算公式。')

    rows = []
    for r in requests:
        gaps = [b - a for a, b in zip(r.token_times, r.token_times[1:])]
        rows.append(dict(policy=policy, repeat=repeat, request_id=r.name,
                         prompt_tokens=len(r.prompt), output_tokens=len(r.generated),
                         arrival_ms=r.arrival_ms, admitted_ms=r.admitted_ms,
                         first_token_ms=r.first_ms, completion_ms=r.finish_ms,
                         ttft_ms=r.first_ms - r.arrival_ms,
                         e2e_ms=r.finish_ms - r.arrival_ms,
                         admission_wait_ms=r.admitted_ms - r.arrival_ms,
                         service_ms=r.service_ms,
                         mean_itl_ms=statistics.mean(gaps) if gaps else None,
                         max_itl_ms=max(gaps) if gaps else None,
                         preemptions=r.preemptions, recovery_ms=r.recovery_ms,
                         recovery_next_token_match=all(r.matches) if r.matches else None,
                         kv_budget_mib=budget / 1024**2))
    return rows, events


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def make_prompt(tokenizer, length, text):
    base = tokenizer.encode(text, add_special_tokens=False)
    if not base:
        raise ValueError('分词结果为空。')
    return (base * ((length + len(base) - 1) // len(base)))[:length]



