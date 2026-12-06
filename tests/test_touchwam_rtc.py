"""RTC semantics through real regional VA/VAT graphs and S9 recomputation."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from touchwam.models.training_rtc import RTCConfig, condition_training_actions, validate_training_rtc
from touchwam.models.compile_options import eager_compiled_regions
from touchwam.training.utils.training_utils import reduce_step_metrics
from tests.test_touchwam_s9 import small_model, loss_args, enable_s9, forward_backward
from tests.test_touchwam_regions import models, regional_inputs


def test_padding_prefix_and_suffix_gradient():
    from touchwam.models.architectures.touchwam.regional import RegionalTouchWAMArchitecture
    actions = torch.randn(3, 5, 4)
    noisy = torch.randn_like(actions)
    pad = torch.zeros_like(actions, dtype=torch.bool)
    pad[0, :, -1] = True
    pad[1, 2:] = True
    pad[2] = True
    mixed, times, mask = condition_training_actions(actions, noisy, torch.tensor([500.,600.,700.]),
        pad, RTCConfig(True,3), torch.tensor([3,3,3]))
    assert times.tolist() == [[0,0,0,500,500],[0,600,600,600,600],[700]*5]
    torch.testing.assert_close(mixed[0,:3], actions[0,:3])
    torch.testing.assert_close(mixed[0,3:], noisy[0,3:])
    pred = torch.randn_like(actions, requires_grad=True)
    stub = SimpleNamespace(_action_valid_mask=RegionalTouchWAMArchitecture._action_valid_mask)
    loss = RegionalTouchWAMArchitecture._regional_action_loss(stub,pred,torch.zeros_like(pred),
        torch.arange(3),SimpleNamespace(training_weight=lambda i:torch.ones(3)),{'action_is_pad':mask})
    loss.backward()
    assert (pred.grad[mask]==0).all() and (pred.grad[~mask]!=0).all()
    assert torch.isfinite(loss)


@pytest.mark.parametrize('modality',['video_only','video_action','video_tactile','video_action_tactile'])
def test_zero_delay_equivalence(monkeypatch,modality):
    model=small_model(monkeypatch); args=loss_args(modality)
    torch.manual_seed(91); baseline=model.compute_loss(**args)
    model.training_rtc=RTCConfig(True,0)
    torch.manual_seed(91); rtc=model.compute_loss(**args)
    for key in ('loss','loss_video','loss_action','loss_tactile'):
        torch.testing.assert_close(rtc[key],baseline[key])
    rtc['loss'].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize('modality,rgb',[('video_action',False),('video_action_tactile',False),('video_action_tactile',True)])
def test_rtc_real_graph_s9_equivalence(monkeypatch,modality,rgb):
    model=small_model(monkeypatch);model.training_rtc=RTCConfig(True,3)
    args=loss_args(modality,rgb=rgb);args['rtc_delay']=torch.tensor([3,1])
    args['action_is_pad']=torch.zeros_like(args['actions'],dtype=torch.bool)
    args['action_is_pad'][:,:,-1]=True
    args['actions'][:,:,-1]=float('nan')
    seen=[]
    hook=model.register_forward_pre_hook(lambda m,a,kw:seen.append((a[0].clone(),a[1].clone(),kw)),with_kwargs=True)
    baseline, before=forward_backward(model,args)
    enable_s9(model)
    with eager_compiled_regions(), patch.object(model.mot_driver,'_step_checkpointed',wraps=model.mot_driver._step_checkpointed) as gc:
        accelerated,after=forward_backward(model,args)
    hook.remove()
    torch.testing.assert_close(accelerated,baseline,rtol=2e-5,atol=2e-6)
    assert before.keys()==after.keys()
    for name in before:
        torch.testing.assert_close(after[name],before[name],rtol=3e-4,atol=2e-5,msg=name)
    assert gc.call_count>0
    for actions,times,kw in seen:
        assert 'rtc_delay' not in kw
        assert times.shape==args['actions'].shape[:2]
        for b,d in enumerate([3,1]):
            torch.testing.assert_close(actions[b,:d,:-1],args['actions'][b,:d,:-1])
            assert (actions[b,:d,-1]==0).all() and (times[b,:d]==0).all()
        assert kw['tactile_timestep'].ndim==1
    assert any('action_backbone' in k and v.abs().sum()>0 for k,v in after.items())
    if rgb or 'tactile' in modality:
        assert any('touch_v2.' in k and v.abs().sum()>0 for k,v in after.items())


def test_per_token_time_compile_keeps_checkpoint_keys():
    from tests.test_mot_driver import _make_action_dit
    ab=_make_action_dit(num_layers=1).eval()
    actions=torch.randn(2,5,7);context=torch.randn(2,3,32);t=torch.tensor([400.,600.]);keys=tuple(ab.state_dict())
    def run(times):
        state=ab.prepare_state(actions,times,context=context)
        q,k,v,post=ab.pre_attn_at_layer_for_compile(0,state)
        state=ab.post_attn_at_layer_for_compile(0,state,v,post)
        return ab.extract_prediction(state)
    scalar=run(t);tokens=t[:,None].expand(2,5).clone()
    torch.testing.assert_close(run(tokens),scalar)
    tokens[:,:2]=0
    assert not torch.allclose(run(tokens),scalar)
    torch.testing.assert_close(torch.compile(run,backend='eager',fullgraph=True)(tokens),run(tokens))
    assert keys==tuple(ab.state_dict())


@pytest.mark.parametrize('modality',['video_action','video_action_tactile'])
@pytest.mark.parametrize('merge',[False,True])
def test_generation_clamps_prefix_independent_of_tactile_time(models,modality,merge):
    _,_,model=models
    args=regional_inputs(batch=1)
    kwargs={k:v for k,v in args.items() if k in ('tactile_maps','tactile_valid','tactile_region_ids','tactile_layout_present','proprio')}
    if modality=='video_action': kwargs={k:v for k,v in kwargs.items() if k=='proprio'}
    prefix=torch.randn(1,4,model.action_dim);seen=[]
    hook=model.register_forward_pre_hook(lambda m,a,kw:seen.append((a[0].clone(),a[1].clone(),kw['tactile_timestep'].clone())),with_kwargs=True)
    result=model.generate(schedule=[(1000,1000),(500,500),(0,0)],prompt='pick',action_num_frames=5,
        decode_video=False,cfg_scale=2,cfg_merge=merge,generation_modality=modality,
        action_prefix=prefix,prefix_length=2,**kwargs)
    hook.remove()
    for a,t,tt in seen:
        torch.testing.assert_close(a[:,:2],prefix[:,:2].expand(a.shape[0],-1,-1))
        assert t.shape==a.shape[:2] and (t[:,:2]==0).all()
        assert tt.ndim==1 and (tt>0).all()
    torch.testing.assert_close(torch.from_numpy(result['actions'][:2]),prefix[0,:2])


@pytest.mark.parametrize('patch',[
    {'resume_config':{}},{'variant':'idm'},{'horizon':16},{'lambda_action':0},
])
def test_rtc_config_rejects_incompatible_resume_and_architecture(patch):
    args=dict(config={'enabled':True,'max_delay_steps':16},variant='touchwam_regions',horizon=32,lambda_action=1)
    args.update(patch)
    with pytest.raises(ValueError):validate_training_rtc(**args)


def test_rtc_config_accepts_exact_resume_and_metrics():
    cfg=dict(enabled=True,max_delay_steps=16,delay_distribution='uniform')
    assert validate_training_rtc(cfg,variant='touchwam_regions',horizon=32,lambda_action=1,
        resume_config={'rtc':cfg})==RTCConfig(True,16)
    losses=dict(total=torch.tensor(1.),video=torch.tensor(.2),action=torch.tensor(.8),
        rtc_prefix_steps=torch.tensor(9),rtc_action_samples=torch.tensor(2))
    metrics=reduce_step_metrics(None,losses,torch.tensor(1.))
    assert metrics['rtc_prefix_steps']==9 and metrics['rtc_action_samples']==2


@pytest.mark.parametrize('delay',[torch.tensor([1.5]),torch.tensor([True]),torch.tensor([-1]),torch.tensor([[1]])])
def test_bad_explicit_delay_rejected(delay):
    a=torch.zeros(1,5,2)
    with pytest.raises(ValueError):condition_training_actions(a,a,torch.ones(1),None,RTCConfig(True,3),delay)


def test_actual_mixture_config_horizon_and_disabled_paths():
    from pathlib import Path
    from hydra import compose, initialize_config_dir
    from touchwam.models.training_rtc import rtc_action_horizon
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1]/"configs"),version_base=None):
        cfg=compose(config_name="experiment/pretrain/touchwam", overrides=["+training.rtc.enabled=true", "+training.rtc.prefix_max_steps=8"])
    assert rtc_action_horizon(cfg.dataloader)==32
    validate_training_rtc(cfg.training.rtc,variant=cfg.model.architecture.variant,
        horizon=rtc_action_horizon(cfg.dataloader),lambda_action=cfg.training.lambda_action)
    assert not validate_training_rtc(None,variant="joint_self_attn",horizon=None,lambda_action=1).enabled
    assert rtc_action_horizon(dict(datasets=dict(
        va=dict(num_frames=33), short=dict(num_frames=9),
        disabled=dict(enabled=False), video=dict(expected_modalities=["video_only"]))))==8
    with pytest.raises(ValueError,match="num_frames"):
        rtc_action_horizon(dict(datasets=dict(va=dict(num_frames=33),invalid={})))
