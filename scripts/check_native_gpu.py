"""Check real XR-1/DINO weights on CUDA using seeded synthetic camera inputs."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
from tempolam.xr1 import load_native
from tempolam.models import TempoLAMCore
from tempolam.runtime import RuntimeState, step
from tempolam.native_inputs import native_messages, ROBOCASA_CAMERAS
from tempolam.preprocessing import DINOFeatures, pooled_instruction


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--dinov2-source', required=True)
    p.add_argument('--dinov2-weights', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    if not a.device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    bridge = load_native(a.checkpoint, a.device)
    processor = AutoProcessor.from_pretrained(a.checkpoint, trust_remote_code=True, use_fast=False)
    dino = DINOFeatures(a.dinov2_source, a.dinov2_weights, a.device)
    images = [Image.fromarray(np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)) for _ in range(4)]
    visual = dino(images)
    assert visual.shape == (4, 1536) and torch.isfinite(visual).all()
    instruction = 'Pick up the sponge and place it on the cutting board.'
    language = pooled_instruction(bridge.model, processor.tokenizer, instruction, a.device)[0].float()
    messages = native_messages({key: images for key, _ in ROBOCASA_CAMERAS}, instruction, 'robocasa365')
    inputs = dict(processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
        return_dict=True, return_tensors='pt', do_resize=False,
        state=torch.zeros(1, 4, 60), robot_type='robocasa365'))
    state = inputs.pop('state')
    mask = inputs.pop('action_mask').bool()
    assert tuple(mask.shape) == (1, 16, 60), mask.shape
    batch = bridge.native_batch(dict(vlm_inputs=inputs, state=state, action_mask=mask,
        action=torch.zeros(mask.shape), loss_mask=mask))
    # The native implementation samples its initial noise internally.
    torch.manual_seed(42)
    with torch.no_grad():
        native = bridge.model(state=batch['state'], action_mask=batch['action_mask'].to(batch['state']),
            num_steps=5, **batch['vlm_inputs']).actions
    torch.manual_seed(42)
    noise = torch.randn_like(batch['action'])
    core = TempoLAMCore().to(a.device)
    out, _ = step(core, RuntimeState(), visual[-1].float(), torch.zeros(60, device=a.device),
                  language, 0.)
    predicted = bridge.predict(batch, out['event_residual'], out['tempo_residual'], noise=noise)
    assert torch.isfinite(predicted).all()
    difference = (native.float() - predicted.float()).abs().max().item()
    # BF16 kernels can round differently when the equivalent timestep expression changes.
    torch.testing.assert_close(predicted, native, atol=0.02, rtol=0.02)
    optimizer = torch.optim.AdamW(core.parameters(), lr=2e-5, weight_decay=.01)
    losses = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        out, _ = step(core, RuntimeState(), visual[-1].float(), torch.zeros(60, device=a.device), language, 0.)
        loss = bridge.loss(batch, out['event_residual'], out['tempo_residual'], noise=noise,
                           time=torch.tensor([.5], device=a.device))
        assert torch.isfinite(loss)
        loss.backward()
        gradients = [v.grad for v in core.parameters() if v.grad is not None]
        assert gradients and all(torch.isfinite(v).all() for v in gradients)
        assert any(torch.count_nonzero(v) for v in gradients)
        assert all(v.grad is None for v in bridge.model.parameters())
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.)
        optimizer.step()
        losses.append(float(loss.detach()))
    result = dict(status='passed', input_kind='seeded synthetic camera/state fixture',
        checkpoint=str(Path(a.checkpoint).resolve()), gpu=torch.cuda.get_device_name(),
        torch=torch.__version__, cuda=torch.version.cuda, feature_shape=list(visual.shape),
        language_shape=list(language.shape), action_shape=list(predicted.shape),
        zero_residual_native_max_abs_difference=difference, native_parity_atol=.02, native_parity_rtol=.02,
        gradient_steps=2, action_losses=losses, backbone_frozen=True,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        scope='Real checkpoint loading, DINO features, native action decoding and conditioning gradients; not task-success evaluation')
    Path(a.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
