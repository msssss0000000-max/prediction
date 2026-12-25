"""Correctness baseline for two-request batched decoding and cache compaction.

Scope: standard full-attention Qwen2 causal models with a dynamic KV cache.
This is a correctness probe, not a serving throughput benchmark.
"""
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


def cases(a_length, b_length, a_output, b_output):
    return [
        ('unequal_ab', [('A', a_length, a_output), ('B', b_length, b_output)]),
        ('unequal_ba', [('B', b_length, b_output), ('A', a_length, a_output)]),
        ('equal_ab', [('A', a_length, a_output), ('B', a_length, b_output)]),
    ]


def schedule(specs):
    return [[name for name, _, limit in specs if step < limit]
            for step in range(max(limit for _, _, limit in specs))]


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
           reference=None, atol=0.05, rtol=0.01, sdpa_math=False, join_after=None):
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
            with attention_context:
                output = model(**kwargs)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='Qwen/Qwen2.5-0.5B')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--dtype', choices=['float32', 'float16', 'bfloat16'], default='float32')
    parser.add_argument('--attn-implementation', choices=['eager', 'sdpa'], default='eager')
    parser.add_argument('--sdpa-math', action='store_true',
                        help='Force SDPA math backend for numerical diagnosis; requires --attn-implementation sdpa.')
    parser.add_argument('--a-length', type=int, default=256)
    parser.add_argument('--b-length', type=int, default=1024)
    parser.add_argument('--a-output', type=int, default=16)
    parser.add_argument('--join-after', type=int, help='Admit B after A has cached this many generated tokens.')
    parser.add_argument('--b-output', type=int, default=32)
    parser.add_argument('--atol', type=float, default=0.05)
    parser.add_argument('--rtol', type=float, default=0.01)
    parser.add_argument('--output-dir', default='batch_decode_results')
    parser.add_argument('--dry-run', action='store_true', help='Validate schedules without importing torch.')
    args = parser.parse_args()
    if min(args.a_length, args.b_length, args.a_output, args.b_output) <= 0:
        parser.error('All lengths must be positive.')
    if args.atol < 0 or args.rtol < 0:
        parser.error('Logit comparison tolerances must be nonnegative.')
    if args.sdpa_math and args.attn_implementation != 'sdpa':
        parser.error('--sdpa-math requires --attn-implementation sdpa.')
    plans = cases(args.a_length, args.b_length, args.a_output, args.b_output)
    if args.join_after is not None:
        if not 0 < args.join_after < args.a_output - 1 or args.b_output < 2:
            parser.error('Join requires at least one A token before joining and two remaining tokens per request.')
        plans = [('dynamic_join', plans[0][1])]
    if args.dry_run:
        if args.join_after is not None:
            a_remaining = args.a_output - args.join_after
            print(json.dumps(dict(a_prefill_width=args.a_length,
                a_kv_at_join=args.a_length + args.join_after, b_kv_at_join=args.b_length,
                joined_width=max(args.a_length + args.join_after, args.b_length),
                batch_decode_calls=min(a_remaining, args.b_output) - 1,
                total_forward_calls=args.join_after + 1 + max(a_remaining, args.b_output))))
            return
        for name, specs in plans:
            rows = schedule(specs)
            print(json.dumps(dict(case=name, forward_calls=len(rows),
                initial_ids=rows[0], final_ids=rows[-1],
                note='Schedule only; model/cache correctness has not been tested.')))
        return

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is not available in this Python environment.')
    torch.manual_seed(0)
    if args.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Avoid overwriting previous correctness evidence.
    if any(out.iterdir()):
        parser.error('Output directory must be empty; use a new name for each run.')
    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype,
                attn_implementation=args.attn_implementation).to(args.device).eval()
    if model.config.model_type != 'qwen2' or getattr(model.config, 'use_sliding_window', False):
        raise ValueError('This initial probe supports full-attention Qwen2 only.')
    max_context = getattr(model.config, 'max_position_embeddings', None)
    if max_context and max(args.a_length, args.b_length) + max(args.a_output, args.b_output) > max_context:
        raise ValueError('Requested context exceeds model.config.max_position_embeddings.')
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError('Tokenizer must have a padding or EOS token ID.')
    metadata = dict(arguments=vars(args), python=platform.python_version(), torch=torch.__version__,
        transformers=transformers.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name() if args.device == 'cuda' else None,
        model_commit=getattr(model.config, '_commit_hash', None),
        attention=args.attn_implementation, sdpa_math=args.sdpa_math, tf32=False,
        scope='Correctness probe; padded full-attention Qwen2 cache; no throughput claims; '
              'fixed output counts, EOS ignored; tolerances are diagnostic, not an accuracy guarantee.')
    (out / 'environment.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    comparisons, summaries, sequences = [], [], {}
    text = dict(A='请介绍操作系统中的虚拟内存。', B='请解释计算机网络中的可靠传输机制。')
    with (out / 'events.jsonl').open('w', encoding='utf-8') as events:
        for case, specs in plans:
            prompts = {name: make_prompt(tokenizer, text[name], length) for name, length, _ in specs}
            reference = {}
            for spec in specs:
                name = spec[0]
                ids, logits, _, _ = decode(torch, model, prompts, [spec], pad_id, events,
                                           case, 'independent', sdpa_math=args.sdpa_math)
                reference[name] = (ids[name], logits[name])
            sequences[case] = {'reference': {name: value[0] for name, value in reference.items()}}
            for mode in ['teacher_forced', 'greedy']:
                ids, _, records, calls = decode(torch, model, prompts, specs, pad_id, events,
                                    case, mode, reference, args.atol, args.rtol,
                                    sdpa_math=args.sdpa_math, join_after=args.join_after)
                comparisons.extend(records)
                sequences[case][mode] = ids
                for name, _, _ in specs:
                    own = [r for r in records if r['request_id'] == name]
                    numerical_fail = [r for r in own if r['logits_close'] is False]
                    token_fail = [r for r in own if not r['token_match']]
                    summaries.append(dict(case=case, mode=mode, request_id=name,
                        output_tokens=len(ids[name]), forward_calls=calls,
                        same_prefix_steps=sum(r['same_prefix'] for r in own),
                        logit_tolerance_failures=len(numerical_fail),
                        first_token_mismatch=token_fail[0]['output_index'] if token_fail else None,
                        greedy_sequence_match=ids[name] == reference[name][0] if mode == 'greedy' else None,
                        max_abs_error=max((r['max_abs_error'] for r in own if r['same_prefix']), default=None)))
            del reference
    for filename, rows in [('comparisons.csv', comparisons), ('summary.csv', summaries)]:
        with (out / filename).open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out / 'tokens.json').write_text(json.dumps(sequences, ensure_ascii=False, indent=2), encoding='utf-8')
    review = any(row['logit_tolerance_failures'] or row['greedy_sequence_match'] is False
                 for row in summaries)
    result = dict(status='REVIEW_REQUIRED' if review else 'CHECKS_PASSED',
                  structural_checks=True, results=str(out.resolve()),
                  note='CHECKS_PASSED covers these cases and tolerances only.')
    (out / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)
    if review:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
