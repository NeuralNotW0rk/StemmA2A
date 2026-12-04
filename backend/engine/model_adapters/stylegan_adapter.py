import math
import random
import os
import json
import tempfile
import sys
import types
import pickle
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.utils import save_image

from .base_adapter import ModelAdapter, operation
from param_graph.elements.base_elements import Asset, GraphElement
from param_graph.elements.artifacts.image_element import Image
from param_graph.elements.artifacts.grating_element import Grating as GratingArtifact
from param_graph.elements.artifacts.latent_element import Latent
from param_graph.elements.models.stylegan_element import StyleGANModel
from utils.uid import XXH3_64, UIDMismatchError
from utils.filesystem import get_path_size
from .stylegan_pti import load_target_image, pivotal_tuning_inversion
from ..cancellation import raise_if_cancelled
from ..results import ArtifactLink, OperationResult

# ==============================================================================
# Dynamic TensorFlow (NVIDIA legacy pkl) check-pointing utilities
# ==============================================================================

class DummyModule(types.ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.__path__ = []

    def __getattr__(self, name):
        if name in ('__path__', '__file__', '__package__'):
            return None
        class DummyClass:
            def __init__(self, *args, **kwargs):
                pass
            def __setstate__(self, state):
                self.__dict__.update(state)
        DummyClass.__name__ = name
        return DummyClass

class DummyFinder:
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith('dnnlib') or fullname.startswith('legacy') or fullname.startswith('torch_utils'):
            from importlib.machinery import ModuleSpec
            return ModuleSpec(fullname, self)
        return None

    def create_module(self, spec):
        return DummyModule(spec.name)

    def exec_module(self, module):
        pass

# Register the meta-path import finder once
if not any(isinstance(f, DummyFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, DummyFinder())

def is_tensorflow_checkpoint(checkpoint) -> bool:
    """Detects if the unpickled object represents a legacy TensorFlow StyleGAN checkpoint."""
    if isinstance(checkpoint, (tuple, list)) and len(checkpoint) >= 3:
        target = checkpoint[2]
    elif isinstance(checkpoint, dict) and 'G_ema' in checkpoint:
        target = checkpoint['G_ema']
    elif isinstance(checkpoint, dict) and any(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        return False
    else:
        target = checkpoint

    if hasattr(target, 'state_dict') and callable(getattr(target, 'state_dict')):
        return False

    if hasattr(target, 'variables'):
        return True
    
    components = getattr(target, 'components', None)
    if components and hasattr(components, 'values'):
        for comp in components.values():
            if hasattr(comp, 'variables'):
                return True
                
    return False

def load_stylegan_checkpoint(ckpt_path):
    """Loads a StyleGAN2 checkpoint, supporting standard PyTorch state_dict, PyTorch pickled objects, and TensorFlow legacy pickle (.pkl)."""
    try:
        # Try loading as a standard PyTorch state_dict
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        return checkpoint, is_tensorflow_checkpoint(checkpoint)
    except Exception as e:
        # Try loading as a pickle (for legacy TF .pkl or raw pickled PyTorch models)
        try:
            with open(ckpt_path, "rb") as f:
                checkpoint = pickle.load(f)
            return checkpoint, is_tensorflow_checkpoint(checkpoint)
        except Exception as p_err:
            raise RuntimeError(f"Failed to load checkpoint as PyTorch ({e}) or legacy Pickle ({p_err})")

def convert_tf_to_pytorch(checkpoint):
    """Converts a TensorFlow StyleGAN2 Network pickle into a PyTorch state dict."""
    if isinstance(checkpoint, (tuple, list)) and len(checkpoint) >= 3:
        G_ema = checkpoint[2]
    elif isinstance(checkpoint, dict) and 'G_ema' in checkpoint:
        G_ema = checkpoint['G_ema']
    else:
        G_ema = checkpoint
    
    tf_vars = {}
    def collect_vars(net):
        variables = getattr(net, 'variables', [])
        for v in variables:
            if isinstance(v, tuple) and len(v) >= 2:
                tf_vars[v[0]] = v[1]
        components = getattr(net, 'components', {})
        if hasattr(components, 'items'):
            for comp in components.values():
                collect_vars(comp)
    collect_vars(G_ema)
    
    res = 4
    for k in tf_vars.keys():
        if '/' in k:
            parts = k.split('/')
            if parts[0].endswith('x' + parts[0].split('x')[-1]) and parts[0].split('x')[0].isdigit():
                res = max(res, int(parts[0].split('x')[0]))
    size = res
    
    channel_multiplier = 2
    conv0_key = "64x64/Conv0_up/weight"
    if conv0_key in tf_vars:
        out_channels = tf_vars[conv0_key].shape[3]
        channel_multiplier = out_channels // (16384 // 64)
    
    state_dict = {}
    
    # style mapping network
    for idx in range(8):
        w_key = f"Dense{idx}/weight"
        b_key = f"Dense{idx}/bias"
        if w_key in tf_vars:
            state_dict[f"style.{idx+1}.weight"] = torch.from_numpy(tf_vars[w_key]).t()
        if b_key in tf_vars:
            state_dict[f"style.{idx+1}.bias"] = torch.from_numpy(tf_vars[b_key])
            
    # Constant input
    if "4x4/Const/const" in tf_vars:
        state_dict["input.input"] = torch.from_numpy(tf_vars["4x4/Const/const"])
        
    # 4x4 block convs
    if "4x4/Conv/weight" in tf_vars:
        w = tf_vars["4x4/Conv/weight"].transpose(3, 2, 0, 1)
        state_dict["conv1.conv.weight"] = torch.from_numpy(w).unsqueeze(0)
    if "4x4/Conv/bias" in tf_vars:
        state_dict["conv1.activate.bias"] = torch.from_numpy(tf_vars["4x4/Conv/bias"])
    if "4x4/Conv/noise_strength" in tf_vars:
        state_dict["conv1.noise.weight"] = torch.tensor([tf_vars["4x4/Conv/noise_strength"]], dtype=torch.float32)
    if "4x4/Conv/mod_weight" in tf_vars:
        state_dict["conv1.conv.modulation.weight"] = torch.from_numpy(tf_vars["4x4/Conv/mod_weight"]).t()
    if "4x4/Conv/mod_bias" in tf_vars:
        state_dict["conv1.conv.modulation.bias"] = torch.from_numpy(tf_vars["4x4/Conv/mod_bias"]) + 1.0
        
    # 4x4 ToRGB
    if "4x4/ToRGB/weight" in tf_vars:
        w = tf_vars["4x4/ToRGB/weight"].transpose(3, 2, 0, 1)
        state_dict["to_rgb1.conv.weight"] = torch.from_numpy(w).unsqueeze(0)
    if "4x4/ToRGB/bias" in tf_vars:
        state_dict["to_rgb1.bias"] = torch.from_numpy(tf_vars["4x4/ToRGB/bias"]).reshape(1, 3, 1, 1)
    if "4x4/ToRGB/mod_weight" in tf_vars:
        state_dict["to_rgb1.conv.modulation.weight"] = torch.from_numpy(tf_vars["4x4/ToRGB/mod_weight"]).t()
    if "4x4/ToRGB/mod_bias" in tf_vars:
        state_dict["to_rgb1.conv.modulation.bias"] = torch.from_numpy(tf_vars["4x4/ToRGB/mod_bias"]) + 1.0
        
    # Resolution convs
    log_size = int(math.log(size, 2))
    for idx in range(3, log_size + 1):
        res_str = f"{2**idx}x{2**idx}"
        
        # Conv0_up
        w_key = f"{res_str}/Conv0_up/weight"
        b_key = f"{res_str}/Conv0_up/bias"
        ns_key = f"{res_str}/Conv0_up/noise_strength"
        mw_key = f"{res_str}/Conv0_up/mod_weight"
        mb_key = f"{res_str}/Conv0_up/mod_bias"
        idx_0 = (idx - 3) * 2
        
        if w_key in tf_vars:
            w = tf_vars[w_key].transpose(3, 2, 0, 1)
            # Flip the weight spatially along the height and width (dimensions 2 and 3) for the upsampling transposed conv
            w = torch.flip(torch.from_numpy(w), [2, 3])
            state_dict[f"convs.{idx_0}.conv.weight"] = w.unsqueeze(0)
        if b_key in tf_vars:
            state_dict[f"convs.{idx_0}.activate.bias"] = torch.from_numpy(tf_vars[b_key])
        if ns_key in tf_vars:
            state_dict[f"convs.{idx_0}.noise.weight"] = torch.tensor([tf_vars[ns_key]], dtype=torch.float32)
        if mw_key in tf_vars:
            state_dict[f"convs.{idx_0}.conv.modulation.weight"] = torch.from_numpy(tf_vars[mw_key]).t()
        if mb_key in tf_vars:
            state_dict[f"convs.{idx_0}.conv.modulation.bias"] = torch.from_numpy(tf_vars[mb_key]) + 1.0
            
        # Conv1
        w_key = f"{res_str}/Conv1/weight"
        b_key = f"{res_str}/Conv1/bias"
        ns_key = f"{res_str}/Conv1/noise_strength"
        mw_key = f"{res_str}/Conv1/mod_weight"
        mb_key = f"{res_str}/Conv1/mod_bias"
        idx_1 = (idx - 3) * 2 + 1
        
        if w_key in tf_vars:
            w = tf_vars[w_key].transpose(3, 2, 0, 1)
            state_dict[f"convs.{idx_1}.conv.weight"] = torch.from_numpy(w).unsqueeze(0)
        if b_key in tf_vars:
            state_dict[f"convs.{idx_1}.activate.bias"] = torch.from_numpy(tf_vars[b_key])
        if ns_key in tf_vars:
            state_dict[f"convs.{idx_1}.noise.weight"] = torch.tensor([tf_vars[ns_key]], dtype=torch.float32)
        if mw_key in tf_vars:
            state_dict[f"convs.{idx_1}.conv.modulation.weight"] = torch.from_numpy(tf_vars[mw_key]).t()
        if mb_key in tf_vars:
            state_dict[f"convs.{idx_1}.conv.modulation.bias"] = torch.from_numpy(tf_vars[mb_key]) + 1.0
            
        # ToRGB
        w_key = f"{res_str}/ToRGB/weight"
        b_key = f"{res_str}/ToRGB/bias"
        mw_key = f"{res_str}/ToRGB/mod_weight"
        mb_key = f"{res_str}/ToRGB/mod_bias"
        idx_rgb = idx - 3
        
        if w_key in tf_vars:
            w = tf_vars[w_key].transpose(3, 2, 0, 1)
            state_dict[f"to_rgbs.{idx_rgb}.conv.weight"] = torch.from_numpy(w).unsqueeze(0)
        if b_key in tf_vars:
            state_dict[f"to_rgbs.{idx_rgb}.bias"] = torch.from_numpy(tf_vars[b_key]).reshape(1, 3, 1, 1)
        if mw_key in tf_vars:
            state_dict[f"to_rgbs.{idx_rgb}.conv.modulation.weight"] = torch.from_numpy(tf_vars[mw_key]).t()
        if mb_key in tf_vars:
            state_dict[f"to_rgbs.{idx_rgb}.conv.modulation.bias"] = torch.from_numpy(tf_vars[mb_key]) + 1.0
            
    # noise buffers
    for noise_idx in range(log_size * 2 - 1):
        noise_key = f"noise{noise_idx}"
        if noise_key in tf_vars:
            state_dict[f"noises.noise_{noise_idx}"] = torch.from_numpy(tf_vars[noise_key])
            
    mean_latent = None
    if "dlatent_avg" in tf_vars:
        mean_latent = torch.from_numpy(tf_vars["dlatent_avg"]).reshape(1, 512)
        
    return state_dict, size, channel_multiplier, mean_latent

# ==============================================================================
# Pure PyTorch StyleGAN2 Generator Fallback Implementation (No C++ Compilation)
# ==============================================================================

def fused_leaky_relu(input, bias=None, negative_slope=0.2, scale=2 ** 0.5):
    """Pure PyTorch fallback for fused bias activation."""
    if bias is not None:
        if input.ndim == 4:
            bias = bias.view(1, -1, 1, 1)
        elif input.ndim == 2:
            bias = bias.view(1, -1)
        res = input + bias
    else:
        res = input
    return F.leaky_relu(res, negative_slope) * scale


def upfirdn2d_native(input, kernel, up_x, up_y, down_x, down_y, pad_x0, pad_x1, pad_y0, pad_y1):
    """Pure PyTorch native implementation of upfirdn2d."""
    _, in_h, in_w, minor = input.shape
    kernel_h, kernel_w = kernel.shape

    out = input.view(-1, in_h, 1, in_w, 1, minor)
    out = F.pad(out, [0, 0, 0, up_x - 1, 0, 0, 0, up_y - 1])
    out = out.view(-1, in_h * up_y, in_w * up_x, minor)

    out = F.pad(
        out, [0, 0, max(pad_x0, 0), max(pad_x1, 0), max(pad_y0, 0), max(pad_y1, 0)]
    )
    out = out[
        :,
        max(-pad_y0, 0) : out.shape[1] - max(-pad_y1, 0),
        max(-pad_x0, 0) : out.shape[2] - max(-pad_x1, 0),
        :,
    ]

    out = out.permute(0, 3, 1, 2)
    out = out.reshape(
        [-1, 1, in_h * up_y + pad_y0 + pad_y1, in_w * up_x + pad_x0 + pad_x1]
    )
    w = torch.flip(kernel, [0, 1]).view(1, 1, kernel_h, kernel_w)
    out = F.conv2d(out, w)
    out = out.reshape(
        -1,
        minor,
        in_h * up_y + pad_y0 + pad_y1 - kernel_h + 1,
        in_w * up_x + pad_x0 + pad_x1 - kernel_w + 1,
    )
    out = out.permute(0, 2, 3, 1)

    return out[:, ::down_y, ::down_x, :]


def upfirdn2d(input, kernel, up=1, down=1, pad=(0, 0)):
    """Convenience wrapper converting tensor layouts to upfirdn2d_native format."""
    x = input.permute(0, 2, 3, 1)
    out = upfirdn2d_native(
        x, kernel, up, up, down, down, pad[0], pad[1], pad[0], pad[1]
    )
    return out.permute(0, 3, 1, 2)


def make_kernel(k):
    k = torch.tensor(k, dtype=torch.float32)
    if k.ndim == 1:
        k = k[None, :] * k[:, None]
    k /= k.sum()
    return k


class PixelNorm(nn.Module):
    def forward(self, input):
        return input * torch.rsqrt(torch.mean(input ** 2, dim=1, keepdim=True) + 1e-8)


class Upsample(nn.Module):
    def __init__(self, kernel, factor=2):
        super().__init__()
        self.factor = factor
        kernel = make_kernel(kernel) * (factor ** 2)
        self.register_buffer('kernel', kernel)
        p = kernel.shape[0] - factor
        pad0 = (p + 1) // 2 + factor - 1
        pad1 = p // 2
        self.pad = (pad0, pad1)

    def forward(self, input):
        return upfirdn2d(input, self.kernel, up=self.factor, down=1, pad=self.pad)


class Blur(nn.Module):
    def __init__(self, kernel, pad, upsample_factor=1):
        super().__init__()
        kernel = make_kernel(kernel)
        if upsample_factor > 1:
            kernel = kernel * (upsample_factor ** 2)
        self.register_buffer('kernel', kernel)
        self.pad = pad

    def forward(self, input):
        return upfirdn2d(input, self.kernel, pad=self.pad)


class EqualLinear(nn.Module):
    def __init__(self, in_dim, out_dim, bias=True, bias_init=0, lr_mul=1, activation=None):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim).div_(lr_mul))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_dim).fill_(bias_init))
        else:
            self.bias = None
        self.activation = activation
        self.scale = (1 / math.sqrt(in_dim)) * lr_mul
        self.lr_mul = lr_mul

    def forward(self, input):
        if self.activation:
            out = F.linear(input, self.weight * self.scale)
            out = fused_leaky_relu(out, self.bias * self.lr_mul, negative_slope=0.2, scale=2 ** 0.5)
        else:
            out = F.linear(input, self.weight * self.scale, bias=self.bias * self.lr_mul)
        return out


class FusedLeakyReLU(nn.Module):
    def __init__(self, channel, negative_slope=0.2, scale=2 ** 0.5):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(channel))
        self.negative_slope = negative_slope
        self.scale = scale

    def forward(self, input):
        return fused_leaky_relu(input, self.bias, self.negative_slope, self.scale)


class ModulatedConv2d(nn.Module):
    def __init__(
        self,
        in_channel,
        out_channel,
        kernel_size,
        style_dim,
        demodulate=True,
        upsample=False,
        blur_kernel=[1, 3, 3, 1],
    ):
        super().__init__()
        self.eps = 1e-8
        self.kernel_size = kernel_size
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.upsample = upsample

        if upsample:
            factor = 2
            p = (len(blur_kernel) - factor) - (kernel_size - 1)
            pad0 = (p + 1) // 2 + factor - 1
            pad1 = p // 2 + 1
            self.blur = Blur(blur_kernel, pad=(pad0, pad1), upsample_factor=factor)

        fan_in = in_channel * kernel_size ** 2
        self.scale = 1 / math.sqrt(fan_in)
        self.padding = kernel_size // 2

        self.weight = nn.Parameter(
            torch.randn(1, out_channel, in_channel, kernel_size, kernel_size)
        )
        self.modulation = EqualLinear(style_dim, in_channel, bias_init=1)
        self.demodulate = demodulate

    def forward(self, input, style):
        batch, in_channel, height, width = input.shape
        style = self.modulation(style).view(batch, 1, in_channel, 1, 1)
        weight = self.scale * self.weight * style

        if self.demodulate:
            demod = torch.rsqrt(weight.pow(2).sum([2, 3, 4]) + 1e-8)
            weight = weight * demod.view(batch, self.out_channel, 1, 1, 1)

        weight = weight.view(
            batch * self.out_channel, in_channel, self.kernel_size, self.kernel_size
        )

        if self.upsample:
            input = input.view(1, batch * in_channel, height, width)
            weight = weight.view(
                batch, self.out_channel, in_channel, self.kernel_size, self.kernel_size
            )
            weight = weight.transpose(1, 2).reshape(
                batch * in_channel, self.out_channel, self.kernel_size, self.kernel_size
            )
            out = F.conv_transpose2d(input, weight, padding=0, stride=2, groups=batch)
            _, _, height, width = out.shape
            out = out.view(batch, self.out_channel, height, width)
            out = self.blur(out)
        else:
            input = input.view(1, batch * in_channel, height, width)
            out = F.conv2d(input, weight, padding=self.padding, groups=batch)
            _, _, height, width = out.shape
            out = out.view(batch, self.out_channel, height, width)

        return out


class NoiseInjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, image, noise=None):
        if noise is None:
            batch, _, height, width = image.shape
            noise = image.new_empty(batch, 1, height, width).normal_()
        return image + self.weight * noise


class ConstantInput(nn.Module):
    def __init__(self, channel, size=4):
        super().__init__()
        self.input = nn.Parameter(torch.randn(1, channel, size, size))

    def forward(self, input):
        batch = input.shape[0]
        return self.input.repeat(batch, 1, 1, 1)


class StyledConv(nn.Module):
    def __init__(
        self,
        in_channel,
        out_channel,
        kernel_size,
        style_dim,
        upsample=False,
        blur_kernel=[1, 3, 3, 1],
        demodulate=True,
    ):
        super().__init__()
        self.conv = ModulatedConv2d(
            in_channel,
            out_channel,
            kernel_size,
            style_dim,
            upsample=upsample,
            blur_kernel=blur_kernel,
            demodulate=demodulate,
        )
        self.noise = NoiseInjection()
        self.activate = FusedLeakyReLU(out_channel)

    def forward(self, input, style, noise=None):
        out = self.conv(input, style)
        out = self.noise(out, noise=noise)
        out = self.activate(out)
        return out


class ToRGB(nn.Module):
    def __init__(self, in_channel, style_dim, upsample=True, blur_kernel=[1, 3, 3, 1]):
        super().__init__()
        if upsample:
            self.upsample = Upsample(blur_kernel)
        else:
            self.upsample = None
        self.conv = ModulatedConv2d(in_channel, 3, 1, style_dim, demodulate=False)
        self.bias = nn.Parameter(torch.zeros(1, 3, 1, 1))

    def forward(self, input, style, skip=None):
        out = self.conv(input, style)
        out = out + self.bias
        if skip is not None and self.upsample is not None:
            skip = self.upsample(skip)
            out = out + skip
        return out


class Generator(nn.Module):
    """Pure PyTorch StyleGAN2 Generator (manipulation-free for hooks compatibility)."""
    def __init__(
        self,
        size,
        style_dim,
        n_mlp,
        channel_multiplier=2,
        blur_kernel=[1, 3, 3, 1],
        lr_mlp=0.01,
    ):
        super().__init__()
        self.size = size
        self.style_dim = style_dim

        layers = [PixelNorm()]
        for _ in range(n_mlp):
            layers.append(EqualLinear(style_dim, style_dim, lr_mul=lr_mlp, activation='fused_lrelu'))
        self.style = nn.Sequential(*layers)

        self.channels = {
            4: 512,
            8: 512,
            16: 512,
            32: 512,
            64: 256 * channel_multiplier,
            128: 128 * channel_multiplier,
            256: 64 * channel_multiplier,
            512: 32 * channel_multiplier,
            1024: 16 * channel_multiplier,
        }

        self.input = ConstantInput(self.channels[4])
        self.conv1 = StyledConv(self.channels[4], self.channels[4], 3, style_dim, blur_kernel=blur_kernel)
        self.to_rgb1 = ToRGB(self.channels[4], style_dim, upsample=False)

        self.log_size = int(math.log(size, 2))
        self.num_layers = (self.log_size - 2) * 2 + 1

        self.noises = nn.Module()
        for layer_idx in range(self.num_layers):
            res = (layer_idx + 5) // 2
            shape = [1, 1, 2 ** res, 2 ** res]
            self.noises.register_buffer(f'noise_{layer_idx}', torch.randn(*shape))

        self.convs = nn.ModuleList()
        self.to_rgbs = nn.ModuleList()

        in_channel = self.channels[4]
        for i in range(3, self.log_size + 1):
            out_channel = self.channels[2 ** i]
            self.convs.append(StyledConv(in_channel, out_channel, 3, style_dim, upsample=True, blur_kernel=blur_kernel))
            self.convs.append(StyledConv(out_channel, out_channel, 3, style_dim, blur_kernel=blur_kernel))
            self.to_rgbs.append(ToRGB(out_channel, style_dim))
            in_channel = out_channel

        self.n_latent = self.log_size * 2 - 2

    def mean_latent(self, n_latent):
        latent_in = torch.randn(n_latent, self.style_dim, device=self.input.input.device)
        latent = self.style(latent_in).mean(0, keepdim=True)
        return latent

    def forward(
        self,
        styles,
        truncation=1,
        truncation_latent=None,
        input_is_latent=False,
        noise=None,
        randomize_noise=True,
    ):
        if not input_is_latent:
            styles = [self.style(s) for s in styles]

        if noise is None:
            if randomize_noise:
                noise = [None] * self.num_layers
            else:
                noise = [getattr(self.noises, f'noise_{i}') for i in range(self.num_layers)]

        if truncation < 1:
            style_t = []
            for style in styles:
                style_t.append(truncation_latent + truncation * (style - truncation_latent))
            styles = style_t

        if len(styles) < 2:
            inject_index = self.n_latent
            if styles[0].ndim < 3:
                latent = styles[0].unsqueeze(1).repeat(1, inject_index, 1)
            else:
                latent = styles[0]
        else:
            inject_index = random.randint(1, self.n_latent - 1)
            latent = styles[0].unsqueeze(1).repeat(1, inject_index, 1)
            latent2 = styles[1].unsqueeze(1).repeat(1, self.n_latent - inject_index, 1)
            latent = torch.cat([latent, latent2], 1)

        out = self.input(latent)
        out = self.conv1(out, latent[:, 0], noise=noise[0])
        skip = self.to_rgb1(out, latent[:, 1])

        i = 1
        for conv1, conv2, noise1, noise2, to_rgb in zip(
            self.convs[::2], self.convs[1::2], noise[1::2], noise[2::2], self.to_rgbs
        ):
            out = conv1(out, latent[:, i], noise=noise1)
            out = conv2(out, latent[:, i + 1], noise=noise2)
            skip = to_rgb(out, latent[:, i + 2], skip)
            i += 2

        return skip, latent


# ==============================================================================
# Model UID Hashing Helper
# ==============================================================================

def _compute_stylegan_uid(file_path: str, uid_generator) -> str:
    abs_path = os.path.abspath(file_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Checkpoint file not found: {abs_path}")
    try:
        checkpoint, is_tf = load_stylegan_checkpoint(abs_path)
    except Exception as e:
        is_container = os.environ.get("RUNNING_IN_CONTAINER") == "true"
        if is_container:
            try:
                print(f"Removing corrupt cached checkpoint file: {abs_path}")
                os.remove(abs_path)
            except Exception:
                pass
        raise
    if is_tf:
        state_dict, _, _, _ = convert_tf_to_pytorch(checkpoint)
    else:
        if isinstance(checkpoint, dict):
            state_dict = checkpoint.get('g_ema') or checkpoint.get('g') or checkpoint
        elif hasattr(checkpoint, 'state_dict'):
            state_dict = checkpoint.state_dict()
        else:
            state_dict = checkpoint
            
    if hasattr(state_dict, 'state_dict'):
        state_dict = state_dict.state_dict()
        
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint weights are not serialized as a dictionary.")
        
    filtered_state_dict = {k: v for k, v in state_dict.items() if 'manipulation' not in k}
    uid = uid_generator.from_state_dict(filtered_state_dict)
    print(f"Computed weight-based UID: {uid}")
    return uid


# ==============================================================================
# StyleGAN2 Model Adapter Implementation
# ==============================================================================

class StyleGANAdapter(ModelAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.name = 'stylegan2'
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.model_info: StyleGANModel | None = None
        self.mean_latent = None
        self.style_dim = 512

    def register_model(self, **kwargs) -> StyleGANModel:
        checkpoint_path = kwargs.get("checkpoint_path")
        
        # Defaults
        size = 256
        channel_multiplier = 2
        checkpoint_uid = kwargs.get("checkpoint_uid")
        size_bytes = kwargs.get("checkpoint_size")

        if checkpoint_path and os.path.exists(checkpoint_path) and os.path.isfile(checkpoint_path):
            if not checkpoint_uid:
                checkpoint_uid = _compute_stylegan_uid(checkpoint_path, self.uid_generator)
            if not size_bytes:
                size_bytes = get_path_size(Path(checkpoint_path))
            checkpoint_asset = Asset(
                path=checkpoint_path,
                uid=checkpoint_uid,
                size=size_bytes
            )
            
            try:
                # Inspect checkpoint for configuration details
                checkpoint, is_tf = load_stylegan_checkpoint(checkpoint_path)
                
                if is_tf:
                    print("Detected legacy TensorFlow .pkl checkpoint on registration. Extracting configuration...")
                    _, size, channel_multiplier, _ = convert_tf_to_pytorch(checkpoint)
                else:
                    if isinstance(checkpoint, dict):
                        state_dict = checkpoint.get('g_ema') or checkpoint.get('g') or checkpoint
                    elif hasattr(checkpoint, 'state_dict'):
                        state_dict = checkpoint.state_dict()
                    else:
                        state_dict = checkpoint

                    if hasattr(state_dict, 'state_dict'):
                        state_dict = state_dict.state_dict()
                    
                    if isinstance(state_dict, dict):
                        conv_keys = [k for k in state_dict.keys() if k.startswith("convs.")]
                        if conv_keys:
                            indices = [int(k.split(".")[1]) for k in conv_keys if k.split(".")[1].isdigit()]
                            if indices:
                                max_idx = max(indices)
                                log_size = (max_idx // 2) + 3
                                size = 2 ** log_size
                                
                                # Detect channel multiplier from a high-resolution block (res >= 64)
                                for idx in sorted(list(set(indices))):
                                    res = 2 ** ((idx // 2) + 3)
                                    if res >= 64:
                                        key = f"convs.{idx}.conv.weight"
                                        if key in state_dict:
                                            out_channels = state_dict[key].shape[1]
                                            channel_multiplier = out_channels // (16384 // res)
                                            break
                print(f"Registered StyleGAN2 model with auto-detected shape: size={size}, multiplier={channel_multiplier}")
            except Exception as e:
                print(f"Warning: Failed to inspect checkpoint parameters on registration: {e}. Using defaults.")
        else:
            import uuid
            checkpoint_uid = "stylegan2_rand_" + str(uuid.uuid4())[:8]
            checkpoint_asset = Asset(path="", uid=checkpoint_uid)

        # Allow explicit overrides if passed in kwargs, else use auto-detected/defaults
        size = int(kwargs.get("size") or size)
        channel_multiplier = int(kwargs.get("channel_multiplier") or channel_multiplier)

        return StyleGANModel(
            id=checkpoint_uid,
            name=kwargs.get("name") or "StyleGAN2",
            checkpoint=checkpoint_asset,
            config={
                "size": size,
                "channel_multiplier": channel_multiplier
            },
            context={}
        )

    def load_model(self, info: StyleGANModel, verify: bool = True):
        if self.model and self.model_info.id == info.id:
            return

        if self.model:
            del self.model
            self.model = None

        ckpt_path = info.checkpoint.path

        if verify and ckpt_path and os.path.exists(ckpt_path) and os.path.isfile(ckpt_path):
            size_bytes = get_path_size(Path(ckpt_path))
            if info.checkpoint.size == size_bytes:
                # Size matches, use the asset's UID as verified
                expected_uid = info.checkpoint.uid
            else:
                # Compute UID from scratch
                print(f"Size mismatch or missing for {ckpt_path}. Hashing checkpoint weights...")
                expected_uid = _compute_stylegan_uid(ckpt_path, self.uid_generator)
            
            if expected_uid != info.checkpoint.uid:
                raise UIDMismatchError("Model checkpoint UID mismatch")

        size = info.config.get("size", 256)
        channel_multiplier = info.config.get("channel_multiplier", 2)

        ckpt_path = info.checkpoint.path
        loaded_state_dict = None
        loaded_mean_latent = None

        if ckpt_path and os.path.exists(ckpt_path) and os.path.isfile(ckpt_path):
            try:
                print(f"Inspecting checkpoint {ckpt_path} to auto-detect model shape...")
                checkpoint, is_tf = load_stylegan_checkpoint(ckpt_path)
                
                if is_tf:
                    print("Detected legacy TensorFlow .pkl checkpoint. Converting weights...")
                    loaded_state_dict, size, channel_multiplier, loaded_mean_latent = convert_tf_to_pytorch(checkpoint)
                else:
                    if isinstance(checkpoint, dict):
                        if 'g_ema' in checkpoint:
                            state_dict = checkpoint['g_ema']
                        elif 'g' in checkpoint:
                            state_dict = checkpoint['g']
                        else:
                            state_dict = checkpoint
                    elif hasattr(checkpoint, 'state_dict'):
                        state_dict = checkpoint.state_dict()
                    else:
                        state_dict = checkpoint
                    
                    if hasattr(state_dict, 'state_dict'):
                        state_dict = state_dict.state_dict()
                    
                    loaded_state_dict = {k: v for k, v in state_dict.items() if 'manipulation' not in k}

                    # Auto-detect size & channel_multiplier from weights keys
                    conv_keys = [k for k in loaded_state_dict.keys() if k.startswith("convs.")]
                    if conv_keys:
                        indices = [int(k.split(".")[1]) for k in conv_keys if k.split(".")[1].isdigit()]
                        if indices:
                            max_idx = max(indices)
                            log_size = (max_idx // 2) + 3
                            size = 2 ** log_size
                            
                            # Find channel_multiplier from high-res block (res >= 64)
                            for idx in sorted(list(set(indices))):
                                res = 2 ** ((idx // 2) + 3)
                                if res >= 64:
                                    key = f"convs.{idx}.conv.weight"
                                    if key in loaded_state_dict:
                                        out_channels = loaded_state_dict[key].shape[1]
                                        channel_multiplier = out_channels // (16384 // res)
                                        break
                print(f"Auto-detected model architecture: size={size}, channel_multiplier={channel_multiplier}")
                # Keep the model info config aligned
                info.config["size"] = size
                info.config["channel_multiplier"] = channel_multiplier
            except Exception as e:
                is_container = os.environ.get("RUNNING_IN_CONTAINER") == "true"
                if is_container:
                    try:
                        print(f"Removing corrupt cached checkpoint file: {ckpt_path}")
                        os.remove(ckpt_path)
                    except Exception:
                        pass
                raise RuntimeError(f"Failed to load checkpoint into StyleGAN2 model from '{ckpt_path}': {e}")

        self.model = Generator(
            size=size,
            style_dim=self.style_dim,
            n_mlp=8,
            channel_multiplier=channel_multiplier
        )

        if loaded_state_dict is not None:
            try:
                print(f"Loading StyleGAN2 weights...")
                missing, unexpected = self.model.load_state_dict(loaded_state_dict, strict=False)
                if missing:
                    weight_missing = [k for k in missing if not k.endswith('.kernel')]
                    if weight_missing:
                        print(f"Warning: Loaded checkpoint has {len(weight_missing)} missing weight keys! First 10: {weight_missing[:10]}")
                if unexpected:
                    print(f"Warning: Loaded checkpoint has {len(unexpected)} unexpected keys! First 10: {unexpected[:10]}")
            except Exception as e:
                raise RuntimeError(f"Failed to load weights into StyleGAN2 model from '{ckpt_path}': {e}")
        else:
            print("No valid checkpoint file. Initializing model with random weights.")

        self.model.to(self.device)
        self.model.eval()
        self.model_info = info

        if loaded_mean_latent is not None:
            self.mean_latent = loaded_mean_latent.to(self.device)
        else:
            with torch.no_grad():
                self.mean_latent = self.model.mean_latent(4096).to(self.device)

    def cleanup(self):
        if self.model:
            del self.model
            self.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @operation(
        name="generate",
        is_standard=True,
        description="Generate images using StyleGAN2 model",
        initiator_types=["model", "grating", "latent", "individual"],
        context_overrides={
            "model": {
                "name": "Generate Image",
                "description": "Generate image from the selected StyleGAN2 model"
            },
            "grating": {
                "name": "generate from grating",
                "description": "Generate image guided by the selected grating structure"
            },
            "individual": {
                "name": "generate exemplar",
                "description": "Generate an image exemplar expressing the selected individual's genome"
            }
        }
    )
    def generate(self, **kwargs) -> tuple[Image, torch.Tensor]:
        truncation = float(kwargs.get("truncation", 0.7))
        seed = kwargs.get("seed", None)
        randomize_noise = bool(kwargs.get("randomize_noise", False))
        init_latent = kwargs.get("init_latent_element")

        if seed is not None:
            torch.manual_seed(seed)
            import random
            random.seed(seed)

        with torch.no_grad():
            if init_latent is not None:
                # An explicit w (e.g. an inversion pivot) is rendered as is: truncating it would pull
                # it toward the average and away from the image it encodes
                w = self._load_w(init_latent)
                img, _ = self.model([w], input_is_latent=True, randomize_noise=randomize_noise)
            else:
                z = torch.randn(1, self.style_dim, device=self.device)
                img, _ = self.model([z], truncation=truncation, truncation_latent=self.mean_latent, randomize_noise=randomize_noise)
            img = img.squeeze(0) # Shape: [3, H, W]

        # Generate unique IDs
        uid_gen = XXH3_64()
        img_id = uid_gen.from_tensor(img)

        # Save output temporarily (engine will move it to the project files)
        temp_dir = tempfile.mkdtemp()
        temp_path = os.path.join(temp_dir, f"{img_id}.png")
        save_image(img, temp_path, normalize=True, value_range=(-1, 1))

        asset = Asset(path=temp_path, uid=img_id, extension=".png")
        size = self.model_info.config.get("size", 256)
        context = {
            "seed": seed,
            "truncation": truncation,
            "size": size
        }
        if init_latent is not None:
            context["init_latent_id"] = init_latent.id

        image_artifact = Image(
            id=img_id,
            name=f"stylegan_latent_{init_latent.id[:8]}" if init_latent is not None else f"stylegan_gen_{seed if seed is not None else 'rand'}",
            context=context,
            file=asset,
            width=size,
            height=size
        )
        image_artifact._temp_dir_ref = temp_dir

        return image_artifact, img

    def _load_w(self, latent_element) -> torch.Tensor:
        """Loads a W ([1, style_dim]) or W+ ([1, n_latent, style_dim]) latent saved as a tensor file."""
        path = latent_element.file.path
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"Latent file not found at {path}")
        w = torch.load(path, map_location=self.device, weights_only=True)
        if w.dim() == 1:
            w = w.unsqueeze(0)
        if w.shape[-1] != self.style_dim or w.dim() not in (2, 3) or (w.dim() == 3 and w.shape[1] != self.model.n_latent):
            raise ValueError(
                f"Latent '{latent_element.id}' has shape {tuple(w.shape)}, which is not a StyleGAN2 W or W+ latent "
                f"for this model (style dim {self.style_dim}, {self.model.n_latent} layers)."
            )
        return w.float()

    @operation(
        name="invert",
        is_standard=True,
        description="Invert an audio or image artifact into the selected model's latent space",
        initiator_types=["model", "image"],
        context_overrides={
            "image": {
                "name": "Invert Image",
                "description": "Invert the selected image with a StyleGAN2 model (pivotal tuning) into a pivot latent and a LoRA grating that reproduces it there"
            }
        }
    )
    def invert(self, **kwargs) -> OperationResult:
        """
        Pivotal Tuning Inversion: projects the source image to a pivot w, then tunes a LoRA grating on the
        synthesis convs so G(w) reproduces it. Returns the pivot Latent and the Grating, linked pivot -> grating:
        generating from the pivot with the grating applied renders the inverted image.
        """
        source_image = kwargs.get("source_image_element")
        if source_image is None or not getattr(source_image, "file", None) or not source_image.file.path:
            raise ValueError("StyleGAN inversion needs a source image.")
        if not os.path.exists(source_image.file.path):
            raise FileNotFoundError(f"Source image not found at {source_image.file.path}")

        projection_steps = int(kwargs.get("projection_steps", 500))
        tuning_steps = int(kwargs.get("tuning_steps", 350))
        rank = int(kwargs.get("rank", 4))
        projection_lr = float(kwargs.get("projection_lr", 0.1))
        tuning_lr = float(kwargs.get("tuning_lr", 1e-3))
        use_lpips = bool(kwargs.get("use_lpips", True))
        seed = kwargs.get("seed", 0)
        if seed is not None:
            torch.manual_seed(int(seed))

        size = self.model_info.config.get("size", 256)
        target = load_target_image(source_image.file.path, size, self.device)

        def progress(phase, step, total, loss):
            # Called after every optimisation step, so a cancelled job stops at its next step
            raise_if_cancelled()
            if step == total or step % 50 == 0:
                print(f"PTI {phase}: step {step}/{total}, loss {loss:.4f}")

        result = pivotal_tuning_inversion(
            self.model,
            target,
            w_avg=self.mean_latent,
            projection_steps=projection_steps,
            tuning_steps=tuning_steps,
            rank=rank,
            projection_lr=projection_lr,
            tuning_lr=tuning_lr,
            use_lpips=use_lpips,
            progress=progress
        )
        grating = result["grating"].cpu()
        w_pivot = result["w_pivot"].cpu()
        source_name = os.path.splitext(os.path.basename(source_image.file.path))[0]
        temp_dir = tempfile.mkdtemp()

        # The pivot: a W latent, rendered with the grating applied to reproduce the image
        latent_id = self.uid_generator.from_tensor(w_pivot)
        latent_path = os.path.join(temp_dir, f"{latent_id}.pt")
        torch.save(w_pivot, latent_path)
        latent = Latent(
            id=latent_id,
            name=f"pti_pivot_{source_name}",
            context={
                "inversion_method": "pti",
                "source_image_id": source_image.id,
                "projection_steps": projection_steps,
                "projection_loss": result["projection_loss"],
                "reconstruction_loss": result["loss"]
            },
            file=Asset(path=latent_path, uid=latent_id, extension=".pt")
        )
        latent._temp_dir_ref = temp_dir

        # The grating tuned around the pivot. Content-addressed over its factors and the pivot it belongs to
        grating_id = self.uid_generator.from_state_dict({**grating.state_dict(), "pivot": w_pivot})
        grating_path = os.path.join(temp_dir, f"{grating_id}.safetensors")
        grating.save(grating_path)

        grating_artifact = GratingArtifact(
            id=grating_id,
            name=f"pti_{source_name}",
            context={
                "inversion_method": "pti",
                "pivot_latent": latent_id,
                "rank": rank,
                "tuning_steps": tuning_steps,
                "tuning_loss": result["tuning_loss"],
                "reconstruction_loss": result["loss"]
            },
            file=Asset(path=grating_path, uid=grating_id, extension=".safetensors"),
            base_model_id=self.model_info.id,
            elements=[{
                "address": element.address,
                "kernel_type": element.kernel_type,
                "metadata": element.metadata
            } for element in grating._nodes]
        )

        return OperationResult(
            outputs=[(latent, w_pivot), (grating_artifact, None)],
            links=[ArtifactLink(source=latent_id, target=grating_id, relation="pivot")]
        )
