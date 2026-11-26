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
               clock=time.perf_counter, sleep=time.sleep):
    """串行执行模型步骤；多个未完成请求共存。B 优先仅为固定对照策略。"""
    events = []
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
        # FIFO：先到先完成；preempt_b：B 一旦到达便优先服务。
        if policy == 'preempt_b':
            ready.sort(key=lambda r: (r.name != 'B', r.arrival_ms))
        else:
            ready.sort(key=lambda r: r.arrival_ms)
        r = ready[0]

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='Qwen/Qwen2.5-0.5B')
    parser.add_argument('--a-length', type=int, default=1024)
    parser.add_argument('--b-length', type=int, default=1024)
    parser.add_argument('--a-output', type=int, default=64)
    parser.add_argument('--b-output', type=int, default=32)
    parser.add_argument('--b-arrival-ms', type=float, default=20)
    parser.add_argument('--kv-budget-mib', type=float, default=None)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output-dir', default='multi_request_results')
    args = parser.parse_args()
    if min(args.a_length, args.b_length, args.a_output, args.b_output, args.repeats) <= 0:
        parser.error('长度、生成数量、重复次数必须为正整数。')
    if args.b_arrival_ms < 0:
        parser.error('B 到达时间不能为负数。')

    import gc
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('需要可用的 CUDA GPU。')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print('正在加载模型……', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16,
        attn_implementation='eager').to('cuda').eval()
    backend = GPUBackend(model)
    cfg = model.config
    heads = getattr(cfg, 'num_key_value_heads', cfg.num_attention_heads)
    dim = getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads
    # 针对当前模型的标准、未量化、无滑窗 KV；2 对应 K 和 V。
    bytes_per_token = 2 * cfg.num_hidden_layers * heads * dim * model.dtype.itemsize
    a_reserve = (args.a_length + args.a_output) * bytes_per_token
    b_reserve = (args.b_length + args.b_output) * bytes_per_token
    budget = (max(a_reserve, b_reserve) if args.kv_budget_mib is None
              else int(args.kv_budget_mib * 1024**2))
    if budget < max(a_reserve, b_reserve):
        parser.error('KV 预算必须能单独容纳每个请求的最大上下文。')

    prompt_a = make_prompt(tokenizer, args.a_length,
                           '请介绍一下计算机操作系统中的内存管理。')
    prompt_b = make_prompt(tokenizer, args.b_length,
                           '请解释计算机网络中的可靠传输机制。')
    def requests():
        return [Request('A', prompt_a, args.a_output, 0, a_reserve),
                Request('B', prompt_b, args.b_output, args.b_arrival_ms, b_reserve)]

    # 每种输入形状都预热；不计入正式时间，期间固定输出长度，不检查 EOS。
    for r in requests():
        backend.prepare(r)
        backend.advance(r, backend.select(r))
        backend.drop(r)
    gc.collect()
    torch.cuda.empty_cache()
    props = torch.cuda.get_device_properties(0)
    metadata = dict(arguments=vars(args), python=platform.python_version(),
                    torch=torch.__version__, transformers=transformers.__version__,
                    cuda_runtime=torch.version.cuda, gpu=props.name,
                    gpu_total_bytes=props.total_memory,
                    model_dtype=str(model.dtype), attention='eager',
                    bytes_per_token=bytes_per_token, kv_budget_bytes=budget,
                    model_commit=getattr(cfg, '_commit_hash', None),
                    note='KV 预算为最大长度预留；不限制临时张量或总显存；模型步骤串行。')
    (out / 'environment.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'GPU: {props.name}; KV 预算: {budget / 1024**2:.3f} MiB', flush=True)

    all_rows, comparisons = [], []
    # 逐次追加事件，失败时也能保留已完成策略的数据。
    with (out / 'events.jsonl').open('w', encoding='utf-8') as event_file:
        for repeat in range(args.repeats):
            outputs = {}
            policies = ['fifo', 'preempt_b'] if repeat % 2 == 0 else ['preempt_b', 'fifo']
            for policy in policies:
                gc.collect()
                torch.cuda.empty_cache()
                backend.sync()
                torch.cuda.reset_peak_memory_stats()
                rs = requests()
                rows, events = run_policy(backend, rs, budget, policy, repeat)
                peak = torch.cuda.max_memory_allocated() / 1024**2
                for row in rows:
                    row['trial_peak_allocated_mib'] = peak
                    all_rows.append(row)
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                for event in events:
                    event_file.write(json.dumps(event, ensure_ascii=False) + '\n')
                event_file.flush()
                outputs[policy] = {r.name: r.generated for r in rs}
                write_csv(out / 'requests.csv', all_rows)
                if policy == 'preempt_b' and not any(r.preemptions for r in rs):
                    print('注意：本轮没有发生抢占。B 可能到达过晚，或预算可同时容纳两请求。', flush=True)
            for name in ('A', 'B'):
                left, right = outputs['fifo'][name], outputs['preempt_b'][name]
                comparisons.append(dict(repeat=repeat, request_id=name,
                                        full_output_match=left == right))
            write_csv(out / 'output_comparison.csv', comparisons)
            (out / f'tokens_repeat_{repeat}.json').write_text(
                json.dumps(outputs, ensure_ascii=False), encoding='utf-8')
    print(f'完成，结果保存在：{out.resolve()}', flush=True)


if __name__ == "__main__":
    main()
