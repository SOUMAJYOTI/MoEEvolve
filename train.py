"""Standalone AdamW training; one invocation runs one configuration."""
from __future__ import annotations
import argparse
from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import yaml

from moegpt.models import GPTConfig, GPTModel
from moegpt.layers.moe.block import MoEBlock
from moegpt.layers.moe.param_count import from_config
from moegpt.data import create_distributed_dataloader
from moegpt.optim import build_adamw_optimizer
from training_math import _ep_clip_grad_norm_


def arguments():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--arch', default='q12-96m', choices=['51m-128m','q12-96m','q16-187m','d768-L12','d768-L16','d768-L24'])
    p.add_argument('--depth', type=int)
    p.add_argument('--experts', type=int, default=32)
    p.add_argument('--lr', type=float, default=1.8e-3)
    p.add_argument('--router-lr', type=float, help='Default: same base LR; no width division for router.')
    p.add_argument('--seed', type=int, default=42, help='Model initialization RNG seed.')
    p.add_argument('--data-seed', type=int, default=42)
    p.add_argument('--data', type=Path)
    p.add_argument('--output', type=Path, required=True)
    horizon = p.add_mutually_exclusive_group()
    horizon.add_argument('--steps', type=int, help='Exact training horizon; also defines the schedule.')
    horizon.add_argument('--tpp', type=float, default=5, help='Tokens per active parameter if --steps is absent.')
    p.add_argument('--grad-accum', type=int, default=8)
    p.add_argument('--eval-interval', type=int, default=100)
    p.add_argument('--val-sequences-per-rank', type=int, default=128)
    p.add_argument('--compile', action='store_true', help='Compile per-block forwards before DDP.')
    p.add_argument('--latent-moe', action=argparse.BooleanOptionalAction, default=None,
                   help='Run routed experts in a d_model/2 latent space with 2x routed hidden width (Marin LatentMoE).')
    p.add_argument('--hybrid-pattern', help="Explicit 'M'/'A' block schedule (e.g. 'AMMM' or 'MMAMMMMMAMMA') overriding mamba2_full_attn_every.")
    p.add_argument('--activation-checkpointing', action='store_true')
    p.add_argument('--expert-parallel', action='store_true')
    p.add_argument('--save-final', action='store_true', help='One checkpoint per rank (expert shards when EP is enabled).')
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--wandb-project', help='Optional W&B project; credentials stay in environment.')
    p.add_argument('--dry-run', action='store_true', help='Resolve geometry and budget without allocating the model.')
    p.add_argument('--smoke', action='store_true', help='Tiny CPU-only geometry, context and batch; never a tuning result.')
    return p.parse_args()


def resolve(a):
    d = yaml.safe_load((Path(__file__).parent/'configs'/f'{a.arch}.yaml').read_text())
    d.update(n_experts=a.experts, use_checkpoint=a.activation_checkpointing, vocab_size=50304, context_window=4096)
    if a.latent_moe is not None:
        d['latent_moe'] = a.latent_moe
    if a.hybrid_pattern is not None:
        d['mamba2_hybrid_pattern'] = a.hybrid_pattern
    if a.depth is not None:
        d['n_layers'] = a.depth
    if a.smoke:
        d.update(d_model=64,n_heads=1,moe_expert_hidden=32,shared_expert_hidden=32,
                 mup_base_width=64,vocab_size=256,context_window=16,mamba2_n_groups=1,
                 mamba2_state_size=8,mamba2_chunk_size=16,moe_expert_path='padded')
        if d.get('moe_latent_dim') is not None:
            d['moe_latent_dim'] = 32
        d['n_layers'] = a.depth if a.depth is not None else 4
        if d.get('mamba2_hybrid_pattern') is not None:
            from moegpt.models.config import normalize_mamba2_hybrid_pattern
            clean_pat = normalize_mamba2_hybrid_pattern(d['mamba2_hybrid_pattern'])
            if clean_pat and (len(clean_pat) > d['n_layers'] or d['n_layers'] % len(clean_pat) != 0):
                tiled = (clean_pat * ((d['n_layers'] // len(clean_pat)) + 1))[:d['n_layers']]
                d['mamba2_hybrid_pattern'] = tiled
    if a.experts < 4 or d['n_layers'] < 4 or d['n_layers'] % 4:
        raise ValueError('Use E>=4 and depth a multiple of 4 to preserve the 3:1 hybrid.')
    if a.lr <= 0 or (a.router_lr is not None and a.router_lr <= 0):
        raise ValueError('Learning rates must be positive.')
    for v in (a.grad_accum,a.eval_interval,a.val_sequences_per_rank):
        if v <= 0: raise ValueError('Batch/evaluation controls must be positive.')
    cfg = GPTConfig(**d)
    counts = from_config(cfg)
    # The analytic calculator covers the backbone; scalar Peri-LN adds two gains/block.
    counts['total'] += 2*cfg.n_layers
    counts['active'] += 2*cfg.n_layers
    counts['sparsity'] = 1-counts['active']/counts['total']
    counts['total_over_active'] = counts['total']/counts['active']
    counts['breakdown']['peri_ln'] = 2*cfg.n_layers
    batch = 4 if a.smoke else 32
    steps = a.steps if a.steps is not None else math.ceil(a.tpp*counts['active']/(batch*cfg.context_window))
    if steps < 1: raise ValueError('Training horizon must be positive.')
    return cfg,counts,batch,steps


def schedule_multiplier(step, total):
    warmup = min(max(int(.02*total),20),max(total-1,1))
    if step < warmup: return step/max(warmup,1)
    progress = (step-warmup)/max(total-warmup,1)
    return 1.0 if progress < .8 else max(0.,(1.-progress)/.2)


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def sync(device):
    if device.type=='cuda':torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate(model, base, loader, sampler, device, sequences):
    model.eval();sampler.set_epoch(0)
    totals=torch.zeros(4,device=device,dtype=torch.float64)
    seen=0
    for x,y in loader:
        if seen >= sequences:break
        take=min(len(x),sequences-seen)
        x,y=x[:take].to(device),y[:take].to(device)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            _,objective=model(x,y)
        parts=base.loss_parts
        vals=torch.stack([parts['ce'],parts['logit_z'],parts['aux']]).double()
        totals[:3]+=vals*take;totals[3]+=take;seen+=take
    if seen!=sequences:raise RuntimeError(f'Validation data too short: {seen}/{sequences} sequences per rank.')
    if dist.is_initialized():dist.all_reduce(totals)
    model.train()
    return dict(zip(['val_ce','val_logit_z','val_aux'],(totals[:3]/totals[3]).tolist()))


def run(a):
    cfg,counts,batch,steps=resolve(a)
    world=int(os.environ.get('WORLD_SIZE','1'));rank=int(os.environ.get('RANK','0'))
    local_rank=int(os.environ.get('LOCAL_RANK','0'))
    if batch%(world*a.grad_accum):raise ValueError('world_size * grad_accum must divide global batch.')
    if a.expert_parallel and (world<2 or cfg.n_experts%world):raise ValueError('EP needs >=2 ranks and E divisible by world size.')
    if a.smoke and a.device!='cpu':raise ValueError('--smoke is a CPU plumbing test.')
    if not a.smoke and a.device!='cuda' and not a.dry_run:raise ValueError('Production geometries require CUDA; use --smoke for CPU.')
    if a.val_sequences_per_rank%(batch//world//a.grad_accum):raise ValueError('Validation sequences/rank must be a multiple of microbatch.')
    if a.smoke and a.steps is None:raise ValueError('Use --steps explicitly for a smoke test.')
    # Fix the documented optimizer/dispatch settings; no inherited sweep overrides.
    os.environ['MOEEVOLVE_EP']='1' if a.expert_parallel else '0'
    os.environ['MOEEVOLVE_UNIFY_OUTPROJ_LR']='0'
    os.environ['MOEEVOLVE_DROPLESS']='0'
    os.environ['MOEEVOLVE_GMM_STRICT']='1'
    os.environ['MOEGPT_MAMBA_KERNELS']='0'
    os.environ['MOEGPT_COMPILE_MAMBA2']='1' if a.compile else '0'
    from moegpt.routing.base import resolve_hybrid_full_attn_flags
    hybrid_sched=''.join('A' if f else 'M' for f in resolve_hybrid_full_attn_flags(cfg)) if cfg.attention_type in ('mamba2','nemotron_h') else None
    manifest={'arch':a.arch,'hybrid_schedule':hybrid_sched,'model':asdict(cfg),'parameter_counts':counts,'optimizer':'adamw',
              'lr':a.lr,'router_lr':a.router_lr if a.router_lr is not None else a.lr,
              'weight_decay':.1,'betas':[.9,.95],'eps':1e-8,'grad_clip':1.,
              'schedule':'wsd','warmup_fraction':.02,'warmup_floor':20,'cooldown_fraction':.2,
              'global_batch_sequences':batch,'tokens_per_step':batch*cfg.context_window,
              'world_size':world,'microbatch_sequences':batch//world//a.grad_accum,
              'grad_accum':a.grad_accum,'steps':steps,'total_tokens':steps*batch*cfg.context_window,
              'seed':a.seed,'data_seed':a.data_seed,'validation_order_seed':42,
              'val_sequences_per_rank':a.val_sequences_per_rank,'expert_parallel':a.expert_parallel,
              'smoke':a.smoke,'torch_version':torch.__version__,'compile':a.compile,
              'residual':'scalar_peri_ln_g0_0.02','output_lr_fan_in_divisor':2}
    if a.dry_run:
        print(json.dumps(manifest,indent=2));return
    if a.data is None:raise ValueError('--data with train.bin/val.bin is required.')
    device=torch.device(f'cuda:{local_rank}' if a.device=='cuda' else 'cpu')
    if device.type=='cuda':torch.cuda.set_device(device)
    else:torch.set_num_threads(1)
    if world>1:dist.init_process_group('nccl' if device.type=='cuda' else 'gloo',timeout=timedelta(seconds=120))
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(a.seed)
    if rank==0:a.output.mkdir(parents=True,exist_ok=False)
    if world>1:dist.barrier()
    train_loader,train_sampler=create_distributed_dataloader(str(a.data/'train.bin'),cfg.context_window,batch,world,rank,grad_accum_steps=a.grad_accum)
    val_loader,val_sampler=create_distributed_dataloader(str(a.data/'val.bin'),cfg.context_window,batch,world,rank,grad_accum_steps=a.grad_accum)
    train_sampler.seed=a.data_seed
    if len(train_loader)<a.grad_accum:raise ValueError('Training data cannot supply one global batch.')
    if len(val_loader)*val_loader.batch_size<a.val_sequences_per_rank:raise ValueError('Validation file is too short.')
    base=GPTModel(cfg).to(device)
    actual=sum(p.numel() for p in base.parameters())
    global_actual=actual
    if a.expert_parallel:
        shard=sum(p.numel() for p in base.parameters() if getattr(p,'_ep_local',False))
        global_actual=actual+(world-1)*shard
    if global_actual!=counts['total']:raise AssertionError(f'Parameter count mismatch: actual={global_actual}, analytic={counts["total"]}')
    opt=build_adamw_optimizer(base,lr=a.lr,router_lr=manifest['router_lr'],weight_decay=.1,betas=(.9,.95),eps=1e-8,hidden_lr_mult=1/cfg.width_mult,fused=device.type=='cuda')
    manifest['peak_group_lrs']=[{'name':g.get('group_name','unnamed'),'lr':g['lr'],'parameters':sum(p.numel() for p in g['params'])} for g in opt.param_groups]
    manifest['device']=str(device)
    manifest['gpu_name']=torch.cuda.get_device_name(device) if device.type=='cuda' else None
    if rank==0:
        manifest['data']={name:{'bytes':(a.data/name).stat().st_size,'sha256':sha256(a.data/name)} for name in ('train.bin','val.bin')}
        (a.output/'config.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(json.dumps(manifest),flush=True)
    if world>1:dist.barrier()
    if a.compile:
        for block in base.blocks:block.forward=torch.compile(block.forward)
    ddp=None;model=base
    if world>1:
        ignored=[n for n,p in base.named_parameters() if getattr(p,'_ep_local',False)]
        if ignored:DDP._set_params_and_buffers_to_ignore_for_model(base,ignored)
        ddp=DDP(base,device_ids=[local_rank] if device.type=='cuda' else None,find_unused_parameters=True)
        model=ddp
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda n:schedule_multiplier(n,steps))
    wb=None
    if a.wandb_project and rank==0:
        import wandb
        wb=wandb.init(project=a.wandb_project,name=a.output.name,config=manifest,dir=str(a.output))
    metrics=(a.output/'metrics.jsonl').open('w') if rank==0 else None
    epoch=0;train_sampler.set_epoch(epoch);it=iter(train_loader)
    model.train();sync(device);started=time.perf_counter()
    for step in range(1,steps+1):
        sync(device);t0=time.perf_counter();opt.zero_grad(set_to_none=True)
        sums=torch.zeros(3,device=device)
        used_lrs=[g['lr'] for g in opt.param_groups]
        for micro in range(a.grad_accum):
            try:x,y=next(it)
            except StopIteration:
                epoch+=1;train_sampler.set_epoch(epoch);it=iter(train_loader);x,y=next(it)
            x,y=x.to(device),y.to(device)
            ctx=ddp.no_sync() if ddp is not None and micro<a.grad_accum-1 else nullcontext()
            with ctx:
                with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                    _,objective=model(x,y)
                (objective/a.grad_accum).backward()
            sums+=torch.stack([base.loss_parts[k] for k in ('ce','logit_z','aux')]).float()/a.grad_accum
        norm=_ep_clip_grad_norm_(base.parameters(),1.)
        valid=torch.isfinite(sums).all() & torch.isfinite(norm)
        if world>1:dist.all_reduce(valid,op=dist.ReduceOp.MIN)
        if not bool(valid):raise FloatingPointError(f'Nonfinite loss/gradient at step {step}')
        opt.step();scheduler.step()
        for m in base.modules():
            if isinstance(m,MoEBlock):m.update_bias()
        if world>1:dist.all_reduce(sums);sums/=world
        sync(device);elapsed=time.perf_counter()-t0
        rec={'step':step,'tokens':step*batch*cfg.context_window,'train_ce':float(sums[0]),
             'train_logit_z':float(sums[1]),'train_aux':float(sums[2]),'grad_norm':float(norm),
             'group_lrs_used':used_lrs,'step_seconds':elapsed,'elapsed_seconds':time.perf_counter()-started}
        if step%a.eval_interval==0 or step==steps:
            rec.update(evaluate(model,base,val_loader,val_sampler,device,a.val_sequences_per_rank))
        if rank==0:
            metrics.write(json.dumps(rec)+'\n');metrics.flush()
            if wb:wb.log(rec,step=step)
            if step%5==0 or 'val_ce' in rec:print(json.dumps(rec),flush=True)
    if a.save_final:
        torch.save({'model':base.state_dict(),'optimizer':opt.state_dict(),'step':steps,'config':manifest,'rank':rank},a.output/f'final-rank{rank}.pt')
    if world>1:dist.barrier()
    if rank==0:
        metrics.close()
        (a.output/'DONE.json').write_text(json.dumps({'steps':steps,'final_val_ce':rec['val_ce'],'elapsed_seconds':time.perf_counter()-started})+'\n')
        if wb:wb.finish()
    if dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':
    run(arguments())
