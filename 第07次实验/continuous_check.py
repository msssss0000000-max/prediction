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


def schedule(spec):
    for t in range(max(start+n for _,n,start in spec.values())):
        active = [k for k,(_,n,start) in spec.items() if start <= t < start+n]
        entering = [k for k in active if spec[k][2] == t]
        done = [k for k in active if sum(spec[k][1:]) == t+1]
        yield t, entering, active, done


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
            rows.append(dict(t=t,stage=kind,active=''.join(active),width=width,
                             valid_tokens=sum(valid),padding=len(active)*width-sum(valid),
                             valid_mib=sum(valid)*unit/2**20,kv_mib=info['kv_bytes']/2**20))
            event(kind,ids=active,valid=valid,**info)

        for t, entering, planned, done in schedule(spec):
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
        summary.append(dict(request=k,output_tokens=len(generated[k]),match=generated[k]==refs[k],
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
    p.add_argument('--case',choices=['base','early'],default='base')
    p.add_argument('--policy',choices=['keep','trim'],default='trim')
    p.add_argument('--output-dir')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    spec=BASE.copy()
    if args.case=='early':
        spec['A']=(1024,32,0)
    if args.dry_run:
        for t,enter,active,done in schedule(spec):
            if enter or done:
                print(t,'join',enter,'active',active,'finish at',t+1,done)
        return
    out=Path(args.output_dir or f'continuous_{args.case}_{args.policy}')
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
