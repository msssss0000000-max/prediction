"""Correctness baseline for two-request batched decoding and cache compaction.

Scope: standard full-attention Qwen2 causal models with a dynamic KV cache.
This is a correctness probe, not a serving throughput benchmark.
"""
import time
import statistics
import argparse
import csv
import inspect
import json
import platform
from contextlib import nullcontext
from pathlib import Path


def make_prompt(tokenizer, text, length):
    base = tokenizer.encode(text, add_special_tokens=False)
    if not base:
        raise ValueError('Prompt tokenization is empty.')
    return (base * ((length + len(base) - 1) // len(base)))[:length]


def cache_tensors(cache):
    if hasattr(cache, 'layers'):
        return [value for layer in cache.layers for name in ('keys', 'values')
                if (value := getattr(layer, name, None)) is not None]
    if hasattr(cache, 'key_cache'):
        return list(cache.key_cache) + list(cache.value_cache)
    if isinstance(cache, (tuple, list)):
        return [value for layer in cache for value in layer[:2]]
    raise TypeError(f'Unsupported cache type: {type(cache).__name__}')


def cache_info(cache, batch_size, width, layers):
    tensors = cache_tensors(cache)
    if len(tensors) != 2 * layers:
        raise AssertionError('Expected K and V for every full-attention layer.')
    for tensor in tensors:
        if tensor.ndim != 4 or tensor.shape[0] != batch_size or tensor.shape[-2] != width:
            raise AssertionError(f'Unexpected KV shape {list(tensor.shape)}, expected batch={batch_size}, width={width}')
    return dict(kv_shape=list(tensors[0].shape),
                kv_bytes=sum(t.numel() * t.element_size() for t in tensors))


def keep_cache_rows(cache, indices):
    if hasattr(cache, 'batch_select_indices'):
        cache.batch_select_indices(indices)
        return cache
    if isinstance(cache, (tuple, list)):
        return tuple(tuple(value.index_select(0, indices) for value in layer)
                     for layer in cache)
    raise TypeError('Cache must support batch_select_indices; record your Transformers version.')


def join_cache(torch, left, right):
    """Align two full-attention caches, preserving their valid KV suffixes."""
    width = max(cache_tensors(left)[0].shape[-2], cache_tensors(right)[0].shape[-2])

    def merge(a, b):
        return torch.cat([torch.nn.functional.pad(t, (0, 0, width - t.shape[-2], 0))
                          for t in (a, b)], dim=0)

    if hasattr(left, 'layers') and hasattr(right, 'layers'):
        for a, b in zip(left.layers, right.layers, strict=True):
            a.keys = merge(a.keys, b.keys)
            a.values = merge(a.values, b.values)
        return left
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        return tuple(tuple(merge(a, b) for a, b in zip(x, y, strict=True))
                     for x, y in zip(left, right, strict=True))
    raise TypeError('Dynamic join requires a layered or legacy tuple cache.')


def decode(torch, model, prompts, specs, pad_id, event_file, case, mode,
           reference=None, atol=0.05, rtol=0.01, sdpa_math=False, join_after=None, probe=None):
    device = next(model.parameters()).device
    active = [name for name, _, _ in specs]
    limits = {name: limit for name, _, limit in specs}
    generated = {name: [] for name in active}
    saved_logits = {name: [] for name in active}
    if join_after is not None:
        active = ['A']
    joined = False
    comparisons = []
    calls = 0
    width = max(len(prompts[name]) for name in active)
    inputs = torch.tensor([[pad_id] * (width - len(prompts[name])) + prompts[name]
                           for name in active], dtype=torch.long, device=device)
    mask = torch.tensor([[0] * (width - len(prompts[name])) + [1] * len(prompts[name])
                         for name in active], dtype=torch.long, device=device)
    cache = None
    forward_parameters = inspect.signature(model.forward).parameters

    def emit(kind, **extra):
        event_file.write(json.dumps(dict(case=case, mode=mode, event=kind, **extra)) + '\n')

    with torch.inference_mode():
        while active:
            positions = (mask.cumsum(-1) - 1).clamp_min(0)
            position_ids = positions[:, -inputs.shape[1]:]
            kwargs = dict(input_ids=inputs, attention_mask=mask,
                          position_ids=position_ids, past_key_values=cache,
                          use_cache=True, return_dict=True)
            if 'cache_position' in forward_parameters:
                past_width = mask.shape[1] - inputs.shape[1]
                kwargs['cache_position'] = torch.arange(past_width, mask.shape[1], device=device)
            attention_context = (torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
                                 if sdpa_math else nullcontext())
            timing = probe is not None and 'width_after' in probe
            if timing:
                torch.cuda.synchronize()
                start = time.perf_counter()
            with attention_context:
                output = model(**kwargs)
            if timing:
                torch.cuda.synchronize()
                probe['tail_forward_ms'] += (time.perf_counter() - start) * 1000
                probe['tail_calls'] += 1
            calls += 1
            cache = output.past_key_values
            logits = output.logits[:, -1, :].float().cpu().clone()
            del output, kwargs
            if not torch.isfinite(logits).all():
                failure = dict(case=case, mode=mode, call=calls, active_ids=active[:],
                    output_counts={name: len(generated[name]) for name in active},
                    input_shape=list(inputs.shape), mask_shape=list(mask.shape),
                    valid_context_lengths=mask.sum(-1).cpu().tolist(),
                    nan_counts=torch.isnan(logits).sum(-1).tolist(),
                    inf_counts=torch.isinf(logits).sum(-1).tolist(),
                    dtype=str(model.dtype))
                emit('nonfinite_logits', **{key: value for key, value in failure.items()
                                           if key not in ('case', 'mode')})
                event_file.flush()
                (Path(event_file.name).parent / 'failure.json').write_text(
                    json.dumps(failure, indent=2), encoding='utf-8')
                raise AssertionError(f'Non-finite logits in {case}/{mode}, call {calls}; see failure.json.')
            info = cache_info(cache, len(active), mask.shape[1], model.config.num_hidden_layers)
            emit('forward', call=calls, active_ids=active[:], input_shape=list(inputs.shape),
                 mask_shape=list(mask.shape), position_ids=position_ids.cpu().tolist(),
                 valid_context_lengths=mask.sum(-1).cpu().tolist(), **info)

            if join_after is not None and not joined and len(generated['A']) == join_after:
                b_inputs = torch.tensor([prompts['B']], dtype=torch.long, device=device)
                b_mask = torch.ones_like(b_inputs)
                b_positions = torch.arange(b_inputs.shape[1], device=device)
                b_kwargs = dict(input_ids=b_inputs, attention_mask=b_mask,
                                position_ids=b_positions.unsqueeze(0), use_cache=True,
                                return_dict=True)
                if 'cache_position' in forward_parameters:
                    b_kwargs['cache_position'] = b_positions
                emit('join_begin', a_generated=join_after, a_valid_length=mask.shape[1],
                     b_prompt_length=b_inputs.shape[1], **info)
                with (torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
                      if sdpa_math else nullcontext()):
                    b_output = model(**b_kwargs)
                calls += 1
                b_info = cache_info(b_output.past_key_values, 1, b_inputs.shape[1],
                                    model.config.num_hidden_layers)
                emit('forward', call=calls, active_ids=['B'], input_shape=list(b_inputs.shape),
                     valid_context_lengths=[b_inputs.shape[1]], **b_info)
                b_logits = b_output.logits[:, -1, :].float().cpu()
                if not torch.isfinite(b_logits).all():
                    emit('nonfinite_logits', call=calls, active_ids=['B'])
                    raise AssertionError('Non-finite B prefill logits.')
                cache = join_cache(torch, cache, b_output.past_key_values)
                del b_output
                width = max(mask.shape[1], b_mask.shape[1])
                mask = torch.cat([torch.nn.functional.pad(m, (width - m.shape[1], 0))
                                  for m in (mask, b_mask)], dim=0)
                logits = torch.cat([logits, b_logits], dim=0)
                active.append('B')
                info = cache_info(cache, 2, width, model.config.num_hidden_layers)
                emit('join_end', active_ids=active[:],
                     valid_context_lengths=mask.sum(-1).cpu().tolist(), **info)
                joined = True

            for row, name in enumerate(active):
                step = len(generated[name])
                predicted = int(logits[row].argmax())
                token = predicted
                if reference is not None:
                    ref_ids, ref_logits = reference[name]
                    comparable = generated[name] == ref_ids[:step]
                    record = dict(case=case, mode=mode, request_id=name, output_index=step,
                                  same_prefix=comparable, predicted_token=predicted,
                                  reference_token=ref_ids[step], token_match=predicted == ref_ids[step],
                                  max_abs_error=None, mean_abs_error=None, logits_close=None,
                                  reference_top2_margin=None)
                    if comparable:
                        target = ref_logits[step]
                        error = (logits[row] - target).abs()
                        top = target.topk(2).values
                        record.update(max_abs_error=float(error.max()),
                                      mean_abs_error=float(error.mean()),
                                      logits_close=bool(torch.allclose(logits[row], target, atol=atol, rtol=rtol)),
                                      reference_top2_margin=float(top[0] - top[1]))
                    comparisons.append(record)
                    if mode == 'teacher_forced':
                        token = ref_ids[step]
                else:
                    saved_logits[name].append(logits[row].clone())
                generated[name].append(token)
                emit('token', request_id=name, output_index=step, token_id=token,
                     predicted_token=predicted)

            survivors = [row for row, name in enumerate(active)
                         if len(generated[name]) < limits[name]]
            finished = [name for row, name in enumerate(active) if row not in survivors]
            for name in finished:
                emit('complete', request_id=name, output_tokens=len(generated[name]))
            if not survivors:
                break
            if len(survivors) != len(active):
                indices = torch.tensor(survivors, dtype=torch.long, device=device)
                before = info['kv_bytes']
                old_ids = active[:]
                cache = keep_cache_rows(cache, indices)
                mask = mask.index_select(0, indices)
                active = [active[row] for row in survivors]
                after = cache_info(cache, len(active), mask.shape[1], model.config.num_hidden_layers)
                emit('compact', old_ids=old_ids, active_ids=active[:],
                     kept_indices=survivors, before_kv_bytes=before, **after)
                if probe is not None:
                    mask = measure_trim(torch, cache, mask, probe)
                    metrics = probe.copy()
                    metrics['scenario'] = metrics.pop('case')
                    emit('trim_check', **metrics)
            inputs = torch.tensor([[generated[name][-1]] for name in active],
                                  dtype=torch.long, device=device)
            mask = torch.cat([mask, torch.ones((len(active), 1), dtype=mask.dtype, device=device)], dim=1)
        del cache, inputs, mask
    expected_calls = (max(limits.values()) if join_after is None
                      else join_after + 1 + max(limits['A'] - join_after, limits['B']))
    if calls != expected_calls or (join_after is not None and not joined):
        raise AssertionError(f'Expected {expected_calls} forward calls, got {calls}.')
    if any(len(generated[name]) != limit for name, limit in limits.items()):
        raise AssertionError('Incorrect generated token count.')
    event_file.flush()
    return generated, saved_logits, comparisons, calls



# case, A input, B input, A output, B output, expected padding, remaining calls
CASES = [('02', 1024, 256, 16, 32, 776, 24),
         ('04', 256, 1024, 32, 8, 760, 16),
         ('03', 256, 264, 16, 32, 0, 24)]


def measure_trim(torch, cache, mask, row):
    if not hasattr(cache, 'layers') or mask.shape[0] != 1:
        raise ValueError('Expected one survivor and a layered Qwen2 dynamic cache.')
    width = mask.shape[1]
    valid = int(mask.sum())
    pad = width - valid
    if not valid or mask[:, :pad].any() or not mask[:, pad:].all():
        raise AssertionError('Expected contiguous valid suffix.')
    layers = len(cache.layers)
    before = cache_info(cache, 1, width, layers)['kv_bytes']
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    start = time.perf_counter()
    if row['policy'] == 'trim' and pad:
        # A slice alone retains the entire backing storage.
        for layer in cache.layers:
            layer.keys = layer.keys[..., pad:, :].clone(memory_format=torch.contiguous_format)
            layer.values = layer.values[..., pad:, :].clone(memory_format=torch.contiguous_format)
        mask = mask[:, pad:].clone()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000
    end = torch.cuda.memory_allocated()
    peak = torch.cuda.max_memory_allocated()
    after = cache_info(cache, 1, mask.shape[1], layers)['kv_bytes']
    if int(cache.get_seq_length()) != mask.shape[1]:
        raise AssertionError('Cache metadata length mismatch')
    row.update(width_before=width, valid=valid, padding=pad, width_after=mask.shape[1],
               kv_before_mib=before/2**20, kv_after_mib=after/2**20,
               allocated_before_mib=allocated/2**20, allocated_after_mib=end/2**20,
               released_mib=(allocated-end)/2**20, peak_extra_mib=(peak-allocated)/2**20,
               operation_ms=elapsed)
    return mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='/root/autodl-tmp/Qwen2.5-0.5B-ms')
    parser.add_argument('--output-dir', default='trim_results')
    parser.add_argument('--repeats', type=int, default=6)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    for case, a, b, n, m, pad, tail in CASES:
        print(case, 'padding:', pad, 'tail calls:', tail, 'expected KV saving MiB:', pad*12288/2**20)
    if args.dry_run:
        return
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('Use a new output directory')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.manual_seed(0)
    env = dict(args=vars(args), torch=torch.__version__, transformers=transformers.__version__,
               gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, dtype='float16',
               attention='sdpa_math', join_after=8, warmups_per_policy=1, cases=CASES)
    (out/'environment.json').write_text(json.dumps(env, indent=2), encoding='utf8')
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16,
            attn_implementation='sdpa').to('cuda').eval()
    if model.config.model_type != 'qwen2' or getattr(model.config, 'use_sliding_window', False):
        raise ValueError('Full attention Qwen2 required')
    rows = []
    with (out/'events.jsonl').open('w') as events, (out/'trials.csv').open('w', newline='') as file:
        for case, a, b, n, m, pad, tail in CASES:
            specs = [('A', a, n), ('B', b, m)]
            prompts = {'A': make_prompt(tok, '请介绍操作系统中的虚拟内存。', a),
                       'B': make_prompt(tok, '请解释计算机网络中的可靠传输机制。', b)}
            ref = {}
            for spec in specs:
                name = spec[0]
                ids, scores, _, _ = decode(torch, model, prompts, [spec], tok.pad_token_id or 0,
                                            events, case, 'independent', sdpa_math=True)
                ref[name] = ids[name], scores[name]
            for rep in range(-1, args.repeats):
                order = ['keep','trim'] if rep % 2 == 0 else ['trim','keep']
                for policy in order:
                    row = dict(case=case, repeat=rep, policy=policy, tail_calls=0, tail_forward_ms=0.)
                    ids, _, records, _ = decode(torch, model, prompts, specs, tok.pad_token_id or 0,
                        events, f'{case}_{rep}_{policy}', 'greedy', ref, sdpa_math=True,
                        join_after=8, probe=row)
                    expected = row['valid'] if policy == 'trim' else row['width_before']
                    if (row['padding'], row['width_after'], row['tail_calls']) != (pad, expected, tail):
                        raise AssertionError(row)
                    row.update(output_match=all(ids[k] == ref[k][0] for k in ids),
                               tolerance_failures=sum(r['logits_close'] is False for r in records),
                               tail_mean_ms=row['tail_forward_ms']/tail,
                               total_ms=row['operation_ms']+row['tail_forward_ms'])
                    if rep < 0:
                        continue
                    if not rows:
                        writer = csv.DictWriter(file, fieldnames=list(row))
                        writer.writeheader()
                    rows.append(row)
                    writer.writerow(row)
                    file.flush()
                    print(case, rep, policy, 'match', row['output_match'], flush=True)
    with (out/'summary.csv').open('w', newline='') as file:
        for case, *_ in CASES:
            for policy in ('keep','trim'):
                group = [r for r in rows if r['case']==case and r['policy']==policy]
                summary = dict(case=case, policy=policy, runs=len(group),
                               mismatches=sum(not r['output_match'] for r in group),
                               tolerance_failures=sum(r['tolerance_failures'] for r in group))
                for key in ('kv_before_mib','kv_after_mib','released_mib','peak_extra_mib',
                            'operation_ms','tail_mean_ms','total_ms'):
                    summary['median_'+key] = round(statistics.median(r[key] for r in group),6)
                if file.tell()==0:
                    writer = csv.DictWriter(file, fieldnames=list(summary))
                    writer.writeheader()
                writer.writerow(summary)
    review = any(not r['output_match'] or r['tolerance_failures'] for r in rows)
    status = 'REVIEW_REQUIRED' if review else 'CHECKS_PASSED'
    (out/'result.json').write_text(json.dumps(dict(status=status, trials=len(rows))), encoding='utf8')
    print(status, out.resolve())


if __name__ == '__main__':
    main()
