"""Continuous batching correctness check for full-attention Qwen2."""
import argparse
import csv
import inspect
import json
import platform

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


# input tokens, output tokens, arrival boundary
BASE = {'A': (1024,64,0), 'B': (256,32,8), 'C': (512,48,16), 'D': (128,16,24)}
TEXT = ['请介绍操作系统中的虚拟内存。','请解释计算机网络中的可靠传输机制。',
        '请解释数据库索引的作用。','请说明二分查找的基本原理。']



BASE.update(A=(1024,32,0), E=(512,16,32), F=(512,16,32))
TEXT = list(TEXT) + ['请介绍进程调度算法。','请介绍数据库事务隔离。']
UNIT = 12288


def schedule(spec, args):
    # FIFO. Reserve enough space for all remaining steps without future admissions.
    pending = []
    start = {}
    remaining = {}
    width = 0
    for t in range(max(v[2] for v in spec.values()) + sum(v[1] for v in spec.values())):
        arrivals = [k for k,v in spec.items() if v[2] == t]
        pending.extend(arrivals)
        admitted = []
        decisions = []
        while pending:
            k = pending[0]
            length, count, _ = spec[k]
            candidate = max(width,length)
            horizon = max([count,*remaining.values()])-1
            reserve = (len(remaining)+1)*(candidate+horizon)*UNIT
            fits = reserve <= args.budget*2**20
            decisions.append(dict(request=k,reserved_mib=reserve/2**20,accepted=fits))
            if not fits:
                if not remaining:
                    raise ValueError(f'{k} cannot fit alone')
                break
            admitted.append(pending.pop(0))
            remaining[k] = count
            start[k] = t
            width = candidate
        done = [k for k,n in remaining.items() if n==1]
        yield t, admitted, list(remaining), done, width, arrivals, pending.copy(), decisions
        for k in done:
            del remaining[k]
        for k in remaining:
            remaining[k] -= 1
        if not remaining:
            width = 0
        elif args.policy=='trim' and done:
            width = max(spec[k][0]+t+1-start[k] for k in remaining)
        else:
            width += 1
        if not remaining and len(start)==len(spec):
            return
    raise AssertionError('Scheduler did not drain')


def run(args, out, spec):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.manual_seed(0)
    env = dict(arguments=vars(args), spec=spec, python=platform.python_version(),
               torch=torch.__version__, transformers=transformers.__version__,
               gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
               dtype='float16', attention='sdpa_math')
    (out/'environment.json').write_text(json.dumps(env, indent=2))
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16,
            attn_implementation='sdpa').to('cuda').eval()
    if model.config.model_type != 'qwen2' or getattr(model.config,'use_sliding_window',False):
        raise ValueError('Requires full-attention Qwen2')
    prompts = {k:make_prompt(tok,text,spec[k][0]) for k,text in zip(spec,TEXT,strict=True)}
    cfg = model.config
    dim = getattr(cfg,'head_dim',None) or cfg.hidden_size//cfg.num_attention_heads
    if 2*cfg.num_hidden_layers*cfg.num_key_value_heads*dim*model.dtype.itemsize != UNIT:
        raise ValueError('Expected 12288 bytes per token')
    explicit = 'cache_position' in inspect.signature(model.forward).parameters
    layers = model.config.num_hidden_layers

    def forward(ids, mask, past=None):
        pos = (mask.cumsum(1)-1).clamp_min(0)[:, -ids.shape[1]:]
        kw = {}
        if explicit:
            kw['cache_position'] = torch.arange(mask.shape[1]-ids.shape[1],mask.shape[1],device='cuda')
        output = model(input_ids=ids, attention_mask=mask, position_ids=pos,
                       past_key_values=past, use_cache=True, return_dict=True, **kw)
        scores = output.logits[:,-1,:].float().cpu().clone()
        if not torch.isfinite(scores).all():
            raise ValueError('Nonfinite logits')
        return output.past_key_values, scores

    def prefill(k):
        ids = torch.tensor([prompts[k]],device='cuda')
        mask = torch.ones_like(ids)
        cache, scores = forward(ids,mask)
        return cache, mask, scores

    def advance(cache, mask, tokens):
        ids = torch.tensor(tokens,device='cuda').unsqueeze(1)
        mask = torch.cat([mask,torch.ones_like(ids)],1)
        cache, scores = forward(ids,mask,cache)
        return cache, mask, scores

    def reference(k):
        cache, mask, scores = prefill(k)
        result = []
        for j in range(spec[k][1]):
            if j:
                cache, mask, scores = advance(cache,mask,[result[-1]])
            result.append(int(scores[0].argmax()))
        return result

    with torch.inference_mode(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),             (out/'events.jsonl').open('w',encoding='utf8') as log:
        refs = {k:reference(k) for k in spec}
        generated = {k:[] for k in spec}
        active = []
        cache = mask = scores = None
        rows = []
        def event(kind,**data):
            log.write(json.dumps(dict(t=t,event=kind,**data))+'\n')
            log.flush()

        def snapshot(kind):
            width = mask.shape[1]
            valid = [len(prompts[k])+len(generated[k]) for k in active]
            expected = torch.arange(width,device='cuda')[None,:] >= width-torch.tensor(valid,device='cuda')[:,None]
            if max(valid)>width or not torch.equal(mask.bool(),expected):
                raise AssertionError((t,active,valid,width))
            info = cache_info(cache,len(active),width,layers)
            if int(cache.get_seq_length()) != width:
                raise AssertionError('Stale cache length')
            unit = info['kv_bytes']//(len(active)*width)
            if unit != UNIT or info['kv_bytes'] > args.budget*2**20:
                raise AssertionError((t,info))
            rows.append(dict(t=t,waiting=''.join(queue),stage=kind,active=''.join(active),width=width,
                             valid_tokens=sum(valid),padding=len(active)*width-sum(valid),
                             valid_mib=sum(valid)*unit/2**20,kv_mib=info['kv_bytes']/2**20))
            event(kind,ids=active,valid=valid,**info)

        starts, finishes = {}, {}
        for t, entering, planned, done, expected_width, arrivals, queue, decisions in schedule(spec,args):
            event('admission',arrivals=arrivals,admitted=entering,queue=queue,decisions=decisions)
            starts.update(dict.fromkeys(entering,t))
            finishes.update(dict.fromkeys(done,t+1))
            for k in entering:
                new, m, s = prefill(k)
                event('prefill',request=k,length=len(prompts[k]))
                if active:
                    cache = join_cache(torch,cache,new)
                    width = max(mask.shape[1],m.shape[1])
                    mask = torch.cat([torch.nn.functional.pad(x,(width-x.shape[1],0)) for x in (mask,m)])
                    scores = torch.cat([scores,s])
                else:
                    cache,mask,scores = new,m,s
                del new,m,s
                active.append(k)
            if active != planned:
                raise AssertionError((active,planned))
            if not active:
                continue
            if mask.shape[1] != expected_width:
                raise AssertionError((t,mask.shape,expected_width))
            snapshot('before_emit')
            tokens = scores.argmax(-1).tolist()
            for k,token in zip(active,tokens,strict=True):
                generated[k].append(token)
                event('token',request=k,index=len(generated[k])-1,token=token)
            if done:
                keep = [i for i,k in enumerate(active) if k not in done]
                active = [active[i] for i in keep]
                event('complete',boundary=t+1,finished=done,survivors=active)
                if not active:
                    cache = mask = scores = None
                    continue
                indices = torch.tensor(keep,device='cuda')
                cache = keep_cache_rows(cache,indices)
                mask = mask.index_select(0,indices)
                pad = mask.shape[1]-int(mask.sum(1).max())
                if args.policy=='trim' and pad:
                    for layer in cache.layers:
                        layer.keys = layer.keys[...,pad:,:].clone()
                        layer.values = layer.values[...,pad:,:].clone()
                    mask = mask[:,pad:].clone()
                event('compact',common_padding=pad,removed=pad if args.policy=='trim' else 0)
            event('decode',ids=active,input_shape=[len(active),1])
            cache,mask,scores = advance(cache,mask,[generated[k][-1] for k in active])
            snapshot('after_decode')
    summary = []
    for k in spec:
        mismatch = next((i for i,(a,b) in enumerate(zip(refs[k],generated[k])) if a!=b),None)
        summary.append(dict(request=k,arrival=spec[k][2],admitted=starts[k],
                            wait_steps=starts[k]-spec[k][2],finish_boundary=finishes[k],output_tokens=len(generated[k]),match=generated[k]==refs[k],
                            first_mismatch=mismatch))
    for name,data in [('steps',rows),('summary',summary)]:
        with (out/(name+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (out/'tokens.json').write_text(json.dumps(dict(reference=refs,generated=generated)))
    return 'CHECKS_PASSED' if all(r['match'] for r in summary) else 'REVIEW_REQUIRED'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='/root/autodl-tmp/Qwen2.5-0.5B-ms')
    p.add_argument('--budget',type=int,choices=[52,66],default=52)
    p.add_argument('--policy',choices=['keep','trim'],default='trim')
    p.add_argument('--output-dir')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    spec=BASE.copy()
    if args.dry_run:
        for t,enter,active,done,width,arrivals,queue,decisions in schedule(spec,args):
            if enter or done or arrivals:
                print(t,'join',enter,'active',active,'waiting',queue,'width',width,'finish after step',done)
        return
    out=Path(args.output_dir or f'exp08_{args.budget}_{args.policy}')
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        p.error('Use a new --output-dir')
    try:
        status=run(args,out,spec)
    except Exception as exc:
        (out/'failure.json').write_text(json.dumps(dict(error=repr(exc))))
        raise
    (out/'result.json').write_text(json.dumps(dict(status=status)))
    print(status,out.resolve())
    if status!='CHECKS_PASSED':
        raise SystemExit(2)


if __name__=='__main__':
    main()
