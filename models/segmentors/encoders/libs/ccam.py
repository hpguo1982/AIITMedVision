

import torch
import torch.nn as nn
from timm.layers import DropPath
import numpy as np



def q_shift(input, shift_pixel=1, gamma=1 / 4, patch_resolution=None):
    assert gamma <= 1 / 4
    B, N, C = input.shape
    input = input.transpose(1, 2).reshape(B, C, patch_resolution[0], patch_resolution[1])
    B, C, H, W = input.shape
    output = torch.zeros_like(input)
    output[:, 0:int(C * gamma), :, shift_pixel:W] = input[:, 0:int(C * gamma), :, 0:W - shift_pixel]
    output[:, int(C * gamma):int(C * gamma * 2), :, 0:W - shift_pixel] = input[:, int(C * gamma):int(C * gamma * 2), :,
                                                                         shift_pixel:W]
    output[:, int(C * gamma * 2):int(C * gamma * 3), shift_pixel:H, :] = input[:, int(C * gamma * 2):int(C * gamma * 3),
                                                                         0:H - shift_pixel, :]
    output[:, int(C * gamma * 3):int(C * gamma * 4), 0:H - shift_pixel, :] = input[:,
                                                                             int(C * gamma * 3):int(C * gamma * 4),
                                                                             shift_pixel:H, :]
    output[:, int(C * gamma * 4):, ...] = input[:, int(C * gamma * 4):, ...]
    return output.flatten(2).transpose(1, 2)

def double_shift(input, shift_pixel=1, gamma=1/4, patch_resolution=None):
    assert gamma <= 1/2
    B, N, C = input.shape
    output = torch.zeros_like(input)
    output[:, shift_pixel:N, int(C*gamma*2):int(C*gamma*3)] = input[:, 0:N-shift_pixel, int(C*gamma*2):int(C*gamma*3)]
    output[:, 0:N-shift_pixel, int(C*gamma*3):int(C*gamma*4)] = input[:, shift_pixel:N, int(C*gamma*3):int(C*gamma*4)]
    return output

class VRWKV_ChannelMix(nn.Module):
    def __init__(self, n_embd, channel_gamma=1 / 4, shift_pixel=1, hidden_rate=2,
                 key_norm=True):
        super().__init__()
        self.n_embd = n_embd
        self._init_weights()
        self.shift_pixel = shift_pixel
        if shift_pixel > 0:
            self.channel_gamma = channel_gamma
        else:
            self.spatial_mix_k = None
            self.spatial_mix_r = None

        hidden_sz = hidden_rate * n_embd
        self.key = nn.Linear(n_embd, hidden_sz, bias=False)
        if key_norm:
            self.key_norm = nn.LayerNorm(hidden_sz)
        else:
            self.key_norm = None
        self.receptance = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(hidden_sz, n_embd, bias=False)

        self.value.scale_init = 0
        self.receptance.scale_init = 0

    def _init_weights(self):
        self.spatial_mix_k = nn.Parameter(torch.ones([1, 1, self.n_embd]) * 0.5)
        self.spatial_mix_r = nn.Parameter(torch.ones([1, 1, self.n_embd]) * 0.5)

    def forward(self, x, patch_resolution=None):
        if self.shift_pixel > 0:
            xx = q_shift(x, self.shift_pixel, self.channel_gamma, patch_resolution)
            #xx = double_shift(x, self.shift_pixel, self.channel_gamma, patch_resolution)
            xk = x * self.spatial_mix_k + xx * (1 - self.spatial_mix_k)
            xr = x * self.spatial_mix_r + xx * (1 - self.spatial_mix_r)
        else:
            xk = x
            xr = x
        k = self.key(xk)
        k = torch.square(torch.relu(k))
        if self.key_norm is not None:
            k = self.key_norm(k)
        kv = self.value(k)
        x = torch.sigmoid(self.receptance(xr)) * kv
        return x


class CCMix(nn.Module):
    def __init__(self, in_dims, target_dim, target_size):
        super(CCMix, self).__init__()
        self.target_dim = target_dim
        self.target_size = target_size
        self.ln1 = nn.LayerNorm(target_dim)
        self.drop_path = DropPath(0.05)
        self.channel = VRWKV_ChannelMix(n_embd=target_dim, channel_gamma=1 / 4, shift_pixel=1, hidden_rate=2)


    def forward(self, features):
        B, C, H, W = features.shape
        concatenated = features.view(B, C, -1).permute(0, 2, 1)  # (B, N, C)
        attn_output = concatenated + self.drop_path(
            self.ln1(self.channel(concatenated, (self.target_size, self.target_size))))

        B, n_patch, hidden = attn_output.size()  # reshape from (B, n_patch, hidden) to (B, h, w, hidde
        h, w = int(np.sqrt(n_patch)), int(np.sqrt(n_patch))
        attn_output = attn_output.permute(0, 2, 1)
        attn_output = attn_output.contiguous().view(B, hidden, h, w)
        return attn_output