"""Frozen, single-recording WavLM path for the Run05 strong-isolation protocol."""

from contextlib import ExitStack
from pathlib import Path

import torch


def load_wavlm(directory, device):
    """Load the local Base Plus checkpoint and reject incomplete loads."""
    from transformers import WavLMModel

    directory = Path(directory).resolve()
    if not (directory / 'config.json').is_file():
        raise FileNotFoundError(f'Local WavLM configuration missing: {directory}')
    model, loading = WavLMModel.from_pretrained(
        str(directory), local_files_only=True, output_loading_info=True,
    )
    if any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise RuntimeError(f'WavLM checkpoint does not fit the encoder: {loading}')
    return model.to(device).eval().requires_grad_(False)


class WavLMIsolatedEncoder:
    """Clear overlapping projections and suppress their keys without changing GroupNorm.

    The native encoder accepts a boolean *frame* keep mask. It clears rejected
    frames before positional convolution and forwards the same mask to all
    attention layers. The top-level WavLMModel would reinterpret a waveform
    attention mask as right padding, so call the frame encoder directly.
    """

    def __init__(self, model):
        config = model.config
        if config.add_adapter or config.hidden_size != 768 or len(model.encoder.layers) != 12:
            raise ValueError('Expected the unadapted 12-layer WavLM-Base-Plus encoder')
        stride, width = 1, 1
        for layer in model.feature_extractor.conv_layers:
            conv = layer.conv
            if conv.dilation != (1,) or conv.padding != (0,):
                raise ValueError('Expected a convolution stack without dilation or padding')
            width += (conv.kernel_size[0] - 1) * stride
            stride *= conv.stride[0]
        if (stride, width) != (320, 400):
            raise ValueError(f'Run05 expects a 320-sample stride and 400-sample support, got {(stride, width)}')
        position = model.encoder.pos_conv_embed.conv
        self.geometry = (stride, width, position.padding[0])
        self.model = model.eval().requires_grad_(False)
        self.weight_probe_count = 0
        self.max_forbidden_attention_probability = 0.0
        self.max_masked_projection_abs = 0.0

    @torch.no_grad()
    def encode_batch(self, normalized, inside=None, protect=False, verify=False, replay=None):
        """Return final frames and unchanged projected CNN frames, both [1,T,768]."""
        if normalized.ndim != 2 or normalized.shape[0] != 1:
            raise ValueError('Stage 2 encodes a single recording at a time')
        if protect != (inside is not None):
            raise ValueError('Pass a frame mask only for strong isolation (protect=True)')
        stride, width, _ = self.geometry
        frames = (normalized.shape[-1] - width) // stride + 1
        if frames < 1:
            raise ValueError('The waveform is shorter than the convolution support')
        if replay is None:
            convolution = self.model.feature_extractor(normalized).transpose(1, 2)
            projected, _ = self.model.feature_projection(convolution)
        else:
            projected = replay
        if projected.shape != (1, frames, 768) or projected.device != normalized.device:
            raise ValueError('Projected features do not match the input waveform geometry or device')
        if inside is None:
            values = self.model.encoder(projected).last_hidden_state
        else:
            if inside.shape != (1, frames) or inside.dtype != torch.bool or inside.device != projected.device:
                raise ValueError('Expected a boolean noisy-frame mask matching the projected frames')
            # The native encoder clears in place; keep the original projection
            # available when evaluating the other window on this same recording.
            frame_keep = ~inside
            if verify:
                values = self._verify_strong(projected.clone(), frame_keep, inside)
            else:
                values = self.model.encoder(projected.clone(), attention_mask=frame_keep).last_hidden_state
        return values, projected

    def _verify_strong(self, projected, frame_keep, inside):
        if not inside.any() or not frame_keep.any():
            raise ValueError('An isolation probe needs at least one rejected and one retained frame')
        position_maxima = []
        attention_maxima = []

        def check_position(_module, args):
            position_maxima.append(args[0][inside].abs().amax())

        def check_attention(_module, _args, kwargs, output):
            if kwargs.get('attention_mask') is not frame_keep:
                raise AssertionError('The positional mask was not passed to the attention layer')
            weights = output[1]
            if weights is None or weights.ndim != 4:
                raise AssertionError('WavLM did not expose attention probabilities for the mask probe')
            attention_maxima.append(weights[..., inside[0]].abs().amax())

        encoder = self.model.encoder
        with ExitStack() as hooks:
            hooks.callback(encoder.pos_conv_embed.register_forward_pre_hook(check_position).remove)
            for layer in encoder.layers:
                hooks.callback(layer.attention.register_forward_hook(check_attention, with_kwargs=True).remove)
            values = encoder(projected, attention_mask=frame_keep).last_hidden_state
        if len(position_maxima) != 1 or len(attention_maxima) != len(encoder.layers):
            raise AssertionError('Strong-isolation probe did not reach every expected module')
        position_max = float(position_maxima[0])
        attention_max = float(torch.stack(attention_maxima).amax())
        if position_max != 0 or attention_max != 0:
            raise AssertionError(f'Nonzero rejected projection or attention: {(position_max, attention_max)}')
        self.max_masked_projection_abs = max(self.max_masked_projection_abs, position_max)
        self.max_forbidden_attention_probability = max(self.max_forbidden_attention_probability, attention_max)
        self.weight_probe_count += len(attention_maxima)
        return values

    def close(self):
        """Match the shared encoder lifecycle. Probe hooks are scoped per call."""
