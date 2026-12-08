import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import train
from moegpt.models import GPTConfig, GPTModel
from moegpt.optim import build_adamw_optimizer
from moegpt.layers.moe.param_count import from_config
from moegpt.layers.attention.mamba2 import exp_segment_sum

ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


def toy(depth=4,experts=8,width=64):
    return GPTConfig(vocab_size=256,context_window=16,d_model=width,n_layers=depth,
        n_heads=width//64,n_experts=experts,topk=4,n_shared_experts=1,
        moe_expert_hidden=width//2,shared_expert_hidden=width//2,moe_dense_layers=1,
        attention_type='mamba2',mamba2_full_attn_every=4,mamba2_full_attn_type='gated',
        mamba2_expand=2,mamba2_head_dim=64,mamba2_n_groups=1,mamba2_state_size=8,
        mamba2_conv_kernel=4,mamba2_chunk_size=16,attn_bias=False,attn_sink=True,
        rope_pos_embds=True,norm_layer_type='rmsnorm',tie_embeddings=True,dropout=0.,
        init_scheme='mup',mup_base_width=64,routing_type='sinkhorn_bal',moe_expert_path='padded',
        qk_norm=True,embed_norm=True,logit_z_loss_weight=1e-4,use_checkpoint=False)


@pytest.mark.parametrize('depth,experts',[(4,8),(8,16),(4,32),(4,128),(4,512),(4,1024)])
def test_depth_expert_backward_and_count(depth,experts,monkeypatch):
    monkeypatch.setenv('MOEEVOLVE_EP','0')
    cfg=toy(depth,experts);torch.manual_seed(42);m=GPTModel(cfg)
    assert sum(p.numel() for p in m.parameters())==from_config(cfg)['total']+2*depth
    x=torch.randint(0,256,(2,16));_,loss=m(x,x.roll(-1,1));loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert all(b.rp.attn_gain.numel()==1 for b in m.blocks)
    assert all(b.rp.normalizes_branch for b in m.blocks)
    assert sum(type(b.attn).__name__=='GatedRopeAttention' for b in m.blocks)==depth//4
    parts=m.loss_parts
    torch.testing.assert_close(loss.detach(),sum(parts.values()))


@pytest.mark.parametrize('width',[64,128])
@pytest.mark.parametrize('lr',[9e-4,1.8e-3])
def test_optimizer_family_rates(width,lr,monkeypatch):
    monkeypatch.setenv('MOEEVOLVE_EP','0');monkeypatch.setenv('MOEEVOLVE_UNIFY_OUTPROJ_LR','0')
    m=GPTModel(toy(width=width));opt=build_adamw_optimizer(m,lr=lr,router_lr=lr,hidden_lr_mult=64/width,fused=False)
    rates={id(p):g['lr'] for g in opt.param_groups for p in g['params']}
    assert len(rates)==len(list(m.parameters()))
    assert rates[id(m.blocks[0].attn.out_proj.weight)]==pytest.approx(lr*64/width/2)
    assert rates[id(m.blocks[3].attn.out_proj.weight)]==pytest.approx(lr*64/width)
    assert rates[id(m.blocks[1].ff.router.linear.weight)]==pytest.approx(lr)


def test_extreme_segment_sum():
    a=torch.tensor([-1e8,-1.,-1.,-1.],requires_grad=True)
    y=exp_segment_sum(a)@torch.ones(4)
    torch.testing.assert_close(y,torch.tensor([1.,1.3678794,1.5032147,1.5530018]))
    y.sum().backward();assert torch.isfinite(a.grad).all()


@pytest.mark.parametrize('depth,experts,lr',[(4,8,'0.0018'),(8,16,'0.0009')])
def test_training_eval_checkpoint(tmp_path,depth,experts,lr):
    data=tmp_path/'data';data.mkdir()
    rng=np.random.default_rng(42)
    for name in ['train','val']:rng.integers(0,256,size=5000,dtype=np.uint16).tofile(data/f'{name}.bin')
    out=tmp_path/'run'
    env={k:v for k,v in os.environ.items() if not k.startswith(('MOE','PERFGPT','WANDB'))}
    result=subprocess.run([sys.executable,str(ROOT/'train.py'),'--smoke','--device','cpu',
        '--depth',str(depth),'--experts',str(experts),'--lr',lr,'--steps','8','--grad-accum','2',
        '--eval-interval','4','--val-sequences-per-rank','4','--data',str(data),'--output',str(out),
        '--save-final'],env=env,cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    rows=[json.loads(x) for x in (out/'metrics.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(1,9))
    assert [r['step'] for r in rows if 'val_ce' in r]==[4,8]
    assert all(np.isfinite(r['grad_norm']) for r in rows)
    cfg=json.loads((out/'config.json').read_text())
    assert cfg['global_batch_sequences']==4 and cfg['microbatch_sequences']==2
    assert cfg['model']['n_layers']==depth and cfg['model']['n_experts']==experts
    assert cfg['optimizer']=='adamw' and cfg['lr']==float(lr)
    assert (out/'DONE.json').exists()
    ckpt=torch.load(out/'final-rank0.pt',map_location='cpu',weights_only=False)
    assert ckpt['step']==8
    m=GPTModel(GPTConfig(**ckpt['config']['model']));m.load_state_dict(ckpt['model'])


def test_schedule():
    assert train.schedule_multiplier(0,600)==0
    assert train.schedule_multiplier(20,600)==1
    assert train.schedule_multiplier(600,600)==0
    assert train.schedule_multiplier(542,600)==pytest.approx(.5)


def test_production_configuration_matrix(monkeypatch):
    from moegpt.routing import list_routing
    for arch in ['51m-128m','q12-96m','q16-187m','d768-L12','d768-L16','d768-L24']:
        for experts in [32,128,512,1024]:
            monkeypatch.setattr(sys,'argv',['train.py','--arch',arch,'--experts',str(experts),
                '--lr','0.0009','--output','unused','--dry-run'])
            a=train.arguments();cfg,counts,batch,steps=train.resolve(a)
            assert cfg.n_experts==experts and cfg.n_layers%4==0
            assert cfg.attention_type=='mamba2' and cfg.attn_sink and not cfg.attn_bias
            assert cfg.routing_type in list_routing() and cfg.init_scheme=='mup'
            assert cfg.topk==4 and cfg.n_shared_experts==1
            expected_hidden=cfg.d_model if cfg.latent_moe else cfg.d_model//2
            assert cfg.moe_expert_hidden==expected_hidden
            assert cfg.shared_expert_hidden==cfg.d_model//2
            assert batch*cfg.context_window==131072
            assert counts['active']<counts['total'] and steps>0
            assert counts['sparsity']==pytest.approx(1-counts['active']/counts['total'])


@pytest.mark.parametrize('arch',['51m-128m','q12-96m','q16-187m'])
def test_latent_moe_iso_routed_params_and_smoke(tmp_path,monkeypatch,arch):
    monkeypatch.setattr(sys,'argv',['train.py','--arch',arch,'--experts','32','--no-latent-moe','--output','unused','--dry-run'])
    base_cfg,base_counts,_,_=train.resolve(train.arguments())
    monkeypatch.setattr(sys,'argv',['train.py','--arch',arch,'--experts','32','--latent-moe','--output','unused','--dry-run'])
    lat_cfg,lat_counts,_,_=train.resolve(train.arguments())
    assert lat_cfg.latent_moe is True
    assert lat_cfg.moe_latent_dim==base_cfg.d_model//2
    assert lat_cfg.moe_expert_hidden==base_cfg.moe_expert_hidden*2
    assert lat_cfg.shared_expert_hidden==base_cfg.shared_expert_hidden
    assert lat_counts['breakdown']['routed_experts']==base_counts['breakdown']['routed_experts']
    assert lat_counts['breakdown']['active_experts']==base_counts['breakdown']['active_experts']
    n_moe=base_cfg.n_layers-base_cfg.moe_dense_layers
    assert lat_counts['breakdown']['latent_proj']==n_moe*(2*base_cfg.d_model*lat_cfg.moe_latent_dim+lat_cfg.moe_latent_dim)
    if arch=='q12-96m':
        data=tmp_path/'data';data.mkdir()
        rng=np.random.default_rng(7)
        for name in ['train','val']:rng.integers(0,256,size=5000,dtype=np.uint16).tofile(data/f'{name}.bin')
        out=tmp_path/'run_latent'
        env={k:v for k,v in os.environ.items() if not k.startswith(('MOE','PERFGPT','WANDB'))}
        result=subprocess.run([sys.executable,str(ROOT/'train.py'),'--smoke','--device','cpu','--latent-moe',
            '--arch',arch,'--experts','8','--steps','4','--grad-accum','2','--eval-interval','2',
            '--val-sequences-per-rank','4','--data',str(data),'--output',str(out),'--save-final'],
            env=env,cwd=ROOT,capture_output=True,text=True,timeout=120)
        assert result.returncode==0,result.stdout+result.stderr
        cfg=json.loads((out/'config.json').read_text())
        assert cfg['model']['latent_moe'] is True
        assert cfg['model']['moe_latent_dim']==32 and cfg['model']['moe_expert_hidden']==64
        ckpt=torch.load(out/'final-rank0.pt',map_location='cpu',weights_only=False)
        reloaded=GPTConfig(**ckpt['config']['model'])
        assert reloaded.moe_latent_dim==32 and reloaded.moe_expert_hidden==64
        m=GPTModel(reloaded);m.load_state_dict(ckpt['model'])


@pytest.mark.parametrize('pattern,expected_attn', [
    (None, [3, 7, 11]),
    ('MMMA', [3, 7, 11]),
    ('AMMM', [0, 4, 8]),
    ('MMAM-MMMM-AMMA', [2, 8, 11]),
    ('M', []),
    ('A', list(range(12))),
])
def test_hybrid_block_schedule_and_smoke(tmp_path, monkeypatch, pattern, expected_attn):
    argv = ['train.py', '--arch', 'q12-96m', '--experts', '32', '--output', 'unused', '--dry-run']
    if pattern is not None:
        argv += ['--hybrid-pattern', pattern]
    monkeypatch.setattr(sys, 'argv', argv)
    cfg, counts, _, _ = train.resolve(train.arguments())
    # Verify lightweight toy width instantiates exact block classes and matches analytic param_count
    tcfg = toy(depth=12, experts=8, width=64)
    tcfg.mamba2_hybrid_pattern = cfg.mamba2_hybrid_pattern
    m = GPTModel(tcfg)
    got_attn = [i for i, b in enumerate(m.blocks) if type(b.attn).__name__ == 'GatedRopeAttention']
    assert got_attn == expected_attn
    assert sum(p.numel() for p in m.parameters()) == from_config(tcfg)['total'] + 2 * 12
    if len(expected_attn) == 3:
        monkeypatch.setattr(sys, 'argv', ['train.py', '--arch', 'q12-96m', '--experts', '32', '--output', 'unused', '--dry-run'])
        _, ref_counts, _, _ = train.resolve(train.arguments())
        assert counts['total'] == ref_counts['total'] and counts['active'] == ref_counts['active']
    if pattern == 'MMAM-MMMM-AMMA':
        data = tmp_path / 'data'; data.mkdir()
        rng = np.random.default_rng(11)
        for name in ['train', 'val']:
            rng.integers(0, 256, size=5000, dtype=np.uint16).tofile(data / f'{name}.bin')
        out = tmp_path / 'run_hybrid'
        env = {k: v for k, v in os.environ.items() if not k.startswith(('MOE', 'PERFGPT', 'WANDB'))}
        res = subprocess.run([
            sys.executable, str(ROOT / 'train.py'), '--smoke', '--device', 'cpu',
            '--arch', 'q12-96m', '--hybrid-pattern', pattern, '--experts', '8', '--steps', '4',
            '--grad-accum', '2', '--eval-interval', '2', '--val-sequences-per-rank', '4',
            '--data', str(data), '--output', str(out), '--save-final',
        ], env=env, cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert res.returncode == 0, res.stdout + res.stderr
        manifest = json.loads((out / 'config.json').read_text())
        assert manifest['hybrid_schedule'] == 'MMAM'
        ckpt = torch.load(out / 'final-rank0.pt', map_location='cpu', weights_only=False)
        m2 = GPTModel(GPTConfig(**ckpt['config']['model'])); m2.load_state_dict(ckpt['model'])
