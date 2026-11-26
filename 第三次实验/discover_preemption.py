"""Probe admission/preemption tradeoffs with one long request and a short stream.

Uses the serial backend from discovery_core.py. KV budgets are scheduler limits.
Fixed output lengths and synthetic prompts are intentional controlled conditions.
"""
import argparse
import gc
import json
import platform
import statistics
import time
from pathlib import Path

from discovery_core import GPUBackend, Request, make_prompt, run_policy, write_csv


def measured_request(backend, prompt, output_tokens, reservation):
    request = Request('probe', prompt, output_tokens, 0, reservation)
    backend.sync()
    start = time.perf_counter()
    prefill_ms = backend.prepare(request)
    decode_ms = []
    kv = backend.kv([request])
    for index in range(output_tokens):
        token = backend.select(request)
        request.history.append(token)
        request.generated.append(token)
        if index + 1 < output_tokens:
            backend.sync()
            step_start = time.perf_counter()
            backend.advance(request, token)
            decode_ms.append((time.perf_counter() - step_start) * 1000)
    backend.drop(request)
    elapsed = (time.perf_counter() - start) * 1000
    return prefill_ms, statistics.median(decode_ms), kv, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='Qwen/Qwen2.5-0.5B')
    parser.add_argument('--long-lengths', type=int, nargs='+', default=[512, 2048, 4096])
    parser.add_argument('--long-output', type=int, default=128)
    parser.add_argument('--short-length', type=int, default=256)
    parser.add_argument('--short-output', type=int, default=16)
    parser.add_argument('--short-count', type=int, default=8)
    parser.add_argument('--interval-factors', type=float, nargs='+', default=[0.5, 1.5, 3.0])
    parser.add_argument('--budget-factors', type=float, nargs='+', default=[1.0, 2.0])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--protect-tokens', type=int, nargs='+', default=[],
                        help='Add protected_N policies for A after recovery, e.g. 4 16 32.')
    parser.add_argument('--arrival-interval-ms', type=float, nargs='+',
                        help='Fixed arrival intervals; overrides calibrated interval factors.')
    parser.add_argument('--first-arrival-ms', type=float,
                        help='Fixed first short-request arrival for every policy.')
    parser.add_argument('--output-dir', default='discovery_results')
    args = parser.parse_args()
    if min(args.long_lengths + [args.long_output, args.short_length,
                               args.short_output, args.short_count, args.repeats]) <= 0:
        parser.error('Lengths, counts and repeats must be positive.')
    if min(args.interval_factors) <= 0 or min(args.budget_factors) < 1:
        parser.error('Intervals must be positive; budget factors must be >= 1.')
    if any(value <= 0 for value in args.protect_tokens):
        parser.error('Protection lengths must be positive.')
    if args.arrival_interval_ms and min(args.arrival_interval_ms) <= 0:
        parser.error('Fixed arrival intervals must be positive.')
    if args.first_arrival_ms is not None and args.first_arrival_ms < 0:
        parser.error('First arrival must be nonnegative.')

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        parser.error('A CUDA GPU is required.')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, attn_implementation='eager'
    ).to('cuda').eval()
    backend = GPUBackend(model)
    cfg = model.config
    if getattr(cfg, 'sliding_window', None) and getattr(cfg, 'use_sliding_window', True):
        parser.error('This probe assumes a standard non-sliding KV cache.')
    heads = getattr(cfg, 'num_key_value_heads', cfg.num_attention_heads)
    head_dim = getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads
    bytes_per_token = 2 * cfg.num_hidden_layers * heads * head_dim * torch.tensor([], dtype=model.dtype).element_size()
    short_prompt = make_prompt(tokenizer, args.short_length, '请解释可靠传输机制。')
    short_reserve = (args.short_length + args.short_output) * bytes_per_token
    metadata = dict(arguments=vars(args), gpu=torch.cuda.get_device_name(0),
                    python=platform.python_version(), torch=torch.__version__,
                    transformers=transformers.__version__, bytes_per_token=bytes_per_token,
                    note='Serial controlled probe; synthetic prompts; fixed known output lengths; '
                         'logical KV budgets; completed finite traces, not steady-state throughput.')
    (out / 'environment.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')

    # Warm up each prompt shape, then retain raw calibration observations.
    calibration = []
    profiles = {}
    for length in sorted(set(args.long_lengths + [args.short_length])):
        prompt = make_prompt(tokenizer, length, '请介绍操作系统中的内存管理。')
        reserve = (length + 8) * bytes_per_token
        measured_request(backend, prompt, 8, reserve)
        samples = []
        for repeat in range(3):
            prefill, step, kv, elapsed = measured_request(backend, prompt, 8, reserve)
            samples.append((prefill, step))
            calibration.append(dict(history_tokens=length, repeat=repeat,
                                    rebuild_ms=prefill, decode_step_ms=step,
                                    kv_bytes=kv, kv_mib=kv / 1024**2))
        profiles[length] = (statistics.median(x[0] for x in samples),
                            statistics.median(x[1] for x in samples))
    write_csv(out / 'calibration.csv', calibration)
    measured_request(backend, short_prompt, max(2, args.short_output), short_reserve)
    short_services = []
    for _ in range(3):
        # Two tokens minimum only for calibration so a decode duration exists.
        short_services.append(measured_request(backend, short_prompt,
                              max(2, args.short_output), short_reserve)[3])
    short_service_ms = statistics.median(short_services)

    all_rows, summaries = [], []
    with (out / 'events.jsonl').open('w', encoding='utf-8') as event_file:
        for length in args.long_lengths:
            long_prompt = make_prompt(tokenizer, length, '请介绍操作系统中的内存管理。')
            long_reserve = (length + args.long_output) * bytes_per_token
            # Fixed for both policies; actual arrival observations are logged.
            first_arrival = args.first_arrival_ms
            if first_arrival is None:
                first_arrival = profiles[length][0] + 8 * profiles[length][1]
            intervals = [(factor, factor * short_service_ms) for factor in args.interval_factors]
            if args.arrival_interval_ms:
                intervals = [(None, interval) for interval in args.arrival_interval_ms]
            for interval_factor, interval in intervals:
                for budget_factor in args.budget_factors:
                    budget = int(max(long_reserve, short_reserve) * budget_factor)
                    for repeat in range(args.repeats):
                        outputs = {}
                        policies = ['fifo', 'short_first']
                        policies += [f'protected_{value}' for value in sorted(set(args.protect_tokens))]
                        offset = repeat % len(policies)
                        policies = policies[offset:] + policies[:offset]
                        trial_summaries = []
                        for policy in policies:
                            protection = int(policy.split('_')[1]) if policy.startswith('protected_') else 0
                            gc.collect()
                            torch.cuda.empty_cache()
                            backend.sync()
                            torch.cuda.reset_peak_memory_stats()
                            requests = [Request('A', long_prompt, args.long_output, 0, long_reserve)]
                            for index in range(args.short_count):
                                requests.append(Request(f'S{index:03d}', short_prompt,
                                    args.short_output, first_arrival + index * interval, short_reserve))
                            rows, events = run_policy(backend, requests, budget, policy, repeat,
                                                     protect_tokens=protection)
                            case = dict(long_length=length, interval_factor=interval_factor,
                                        interval_ms=interval, budget_factor=budget_factor,
                                        first_arrival_ms=first_arrival)
                            for row in rows:
                                row.update(case)
                                all_rows.append(row)
                            for event in events:
                                event.update(case)
                                event_file.write(json.dumps(event, ensure_ascii=False) + '\n')
                            event_file.flush()
                            long_row = next(row for row in rows if row['request_id'] == 'A')
                            short_rows = [row for row in rows if row['request_id'] != 'A']
                            span = max(row['completion_ms'] for row in rows)
                            recovery = sum(row['recovery_ms'] for row in rows)
                            outputs[policy] = {r.name: r.generated[:] for r in requests}
                            summary = dict(case, repeat=repeat, policy=policy,
                                protect_tokens=protection,
                                a_preemptions=long_row['preemptions'], a_e2e_ms=long_row['e2e_ms'],
                                a_max_itl_ms=long_row['max_itl_ms'],
                                short_mean_ttft_ms=statistics.mean(row['ttft_ms'] for row in short_rows),
                                short_max_ttft_ms=max(row['ttft_ms'] for row in short_rows),
                                recovery_total_ms=recovery, recovery_time_fraction=recovery / span,
                                trace_duration_ms=span, completed_requests=len(rows),
                                finite_trace_requests_per_s=len(rows) * 1000 / span,
                                peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2,
                                recovery_next_token_match=all(match for r in requests for match in r.matches)
                                    if any(r.matches for r in requests) else None,
                                cross_policy_output_match=None)
                            summaries.append(summary)
                            trial_summaries.append(summary)
                            write_csv(out / 'requests.csv', all_rows)
                            write_csv(out / 'summary.csv', summaries)
                            print(json.dumps(summary, ensure_ascii=False), flush=True)
                        for summary in trial_summaries:
                            summary['cross_policy_output_match'] = outputs['fifo'] == outputs[summary['policy']]
                        write_csv(out / 'summary.csv', summaries)
    print(f'Results: {out.resolve()}', flush=True)


if __name__ == '__main__':
    main()
