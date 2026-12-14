# =============================================================================
# ZKSA.py —— DTDU 展开网络的「DAUHST 先验」版本
#
# 论文：Data-term-decoupled unfolding for dual-camera compressive
#       hyperspectral imaging（Optics & Laser Technology, 2026）
#
# 结构：K=3 阶段深度展开（deep unfolding）
#       每阶段 = RGB 数据项闭式解 D_R → CASSI 数据项 D_C → 先验去噪 P
#       D_R 只做 3×3 求逆（Woodbury），D_C 只做逐元素除法，
#       两者都不含可学习卷积核；可学习参数集中在 PE（HyPaNet）与 P（HST）。
#
# 与 ZKSI.py 的关系：
#       求解器逐行相同，仅先验网络不同：本文件用 DAUHST 的 HST，
#       ZKSI.py 用 In2SET。另有两处工程差异（srf 归一化、RGB 用法）。
#
# 记号约定：
#       y      [b, 256, 310]      CASSI 2D 测量（28 波段、step=2、256+54=310）
#       Phi    [b, 28, 256, 310]  编码孔径掩膜（含色散）
#       Phi_s  [b, 256, 310]      Phi 沿波段的平方和 = diag(Phi Phi^T)
#       rgb    [b, 3, 256, 256]   引导 RGB
#       srf    [b, 3, 28]         光谱响应曲线
#       x, z   [b, 28, 256, 256]  高光谱估计 / 去噪后的估计
# =============================================================================
import torch.nn as nn
import torch
import torch.nn.functional as F
from einops import rearrange
import math
import warnings
from torch import einsum
from torch.utils.checkpoint import checkpoint

# 截断正态初始化：在 [a, b] 内反解均匀分布再 erfinv，
# ViT 系（Transformer）权重常用，避免初始值过大。
def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x):
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",
                      stacklevel=2)
    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    # type: (Tensor, float, float, float, float) -> Tensor
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


# PreNorm：先 LayerNorm 再进子层（attention / FFN），
# 残差连接在调用处另加。
class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, *args, **kwargs):
        x = self.norm(x)
        return self.fn(x, *args, **kwargs)


class GELU(nn.Module):
    def forward(self, x):
        return F.gelu(x)


# HS_MSA = Half-Shuffle Multi-head Self-Attention（DAUHST 的核心注意力）。
# 输入 [b,h,w,c]，输出同形。通道劈成两半：
#   · 前半 → 8×8 窗口内 local attention（窗口内 64 个 token 互相看）
#   · 后半 → 把「窗口」当 token 的 non-local attention（窗口间互相看）
# 两半沿通道拼接：用一半通道换全局感受野，计算量远小于全图注意力。
class HS_MSA(nn.Module):
    def __init__(
            self,
            dim,
            window_size=(8, 8),
            dim_head=28,
            heads=8,
            only_local_branch=False
    ):
        super().__init__()

        self.dim = dim
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.window_size = window_size
        self.only_local_branch = only_local_branch

        # position embedding
        # 两套位置编码：
        #   seq_l1 = 窗口内 token 数 = 8×8 = 64
        #   seq_l2 = 窗口间 token 数，由 256//heads 反推
        # heads==1 时只走 local 分支，只需一套编码。
        # 注意 256//heads 隐含输入 256×256、3 尺度、28 波段（换尺寸会静默错位）。
        if only_local_branch:
            seq_l = window_size[0] * window_size[1]
            self.pos_emb = nn.Parameter(torch.Tensor(1, heads, seq_l, seq_l))
            trunc_normal_(self.pos_emb)
        else:
            seq_l1 = window_size[0] * window_size[1]
            self.pos_emb1 = nn.Parameter(torch.Tensor(1, 1, heads//2, seq_l1, seq_l1))
            h,w = 256//self.heads,256//self.heads
            seq_l2 = h*w//seq_l1
            self.pos_emb2 = nn.Parameter(torch.Tensor(1, 1, heads//2, seq_l2, seq_l2))
            trunc_normal_(self.pos_emb1)
            trunc_normal_(self.pos_emb2)

        # q/k/v 投影：k、v 合并成一个 Linear 再 chunk，省一次矩阵乘。
        # inner_dim = dim_head × heads，在本模型里恒等于当前 stage 的通道数。
        inner_dim = dim_head * heads
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim)

    def forward(self, x):
        """
        x: [b,h,w,c]
        return out: [b,h,w,c]
        """
        # 前向全程在 NHWC 上做注意力，只有 FFN 会临时转回 NCHW 用深度卷积。
        b, h, w, c = x.shape
        w_size = self.window_size
        assert h % w_size[0] == 0 and w % w_size[1] == 0, 'fmap dimensions must be divisible by the window size'
        # heads==1（第一层 28 通道）走单分支：窗口化后一次算 qkv 与注意力。
        if self.only_local_branch:
            x_inp = rearrange(x, 'b (h b0) (w b1) c -> (b h w) (b0 b1) c', b0=w_size[0], b1=w_size[1])
            q = self.to_q(x_inp)
            k, v = self.to_kv(x_inp).chunk(2, dim=-1)
            q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), (q, k, v))
            q *= self.scale
            sim = einsum('b h i d, b h j d -> b h i j', q, k)
            sim = sim + self.pos_emb
            attn = sim.softmax(dim=-1)
            out = einsum('b h i j, b h j d -> b h i d', attn, v)
            out = rearrange(out, 'b h n d -> b n (h d)')
            out = self.to_out(out)
            out = rearrange(out, '(b h w) (b0 b1) c -> b (h b0) (w b1) c', h=h // w_size[0], w=w // w_size[1],
                            b0=w_size[0])
        else:
            # 其余层走双分支：q/k/v 各按通道劈半，分别做 local / non-local。
            q = self.to_q(x)
            k, v = self.to_kv(x).chunk(2, dim=-1)
            q1, q2 = q[:,:,:,:c//2], q[:,:,:,c//2:]
            k1, k2 = k[:,:,:,:c//2], k[:,:,:,c//2:]
            v1, v2 = v[:,:,:,:c//2], v[:,:,:,c//2:]

            # local branch
            q1, k1, v1 = map(lambda t: rearrange(t, 'b (h b0) (w b1) c -> b (h w) (b0 b1) c',
                                              b0=w_size[0], b1=w_size[1]), (q1, k1, v1))
            q1, k1, v1 = map(lambda t: rearrange(t, 'b n mm (h d) -> b n h mm d', h=self.heads//2), (q1, k1, v1))
            q1 *= self.scale
            sim1 = einsum('b n h i d, b n h j d -> b n h i j', q1, k1)
            sim1 = sim1 + self.pos_emb1
            attn1 = sim1.softmax(dim=-1)
            out1 = einsum('b n h i j, b n h j d -> b n h i d', attn1, v1)
            out1 = rearrange(out1, 'b n h mm d -> b n mm (h d)')

            # non-local branch
            q2, k2, v2 = map(lambda t: rearrange(t, 'b (h b0) (w b1) c -> b (h w) (b0 b1) c',
                                                 b0=w_size[0], b1=w_size[1]), (q2, k2, v2))
            q2, k2, v2 = map(lambda t: t.permute(0, 2, 1, 3), (q2.clone(), k2.clone(), v2.clone()))
            q2, k2, v2 = map(lambda t: rearrange(t, 'b n mm (h d) -> b n h mm d', h=self.heads//2), (q2, k2, v2))
            q2 *= self.scale
            sim2 = einsum('b n h i d, b n h j d -> b n h i j', q2, k2)
            sim2 = sim2 + self.pos_emb2
            attn2 = sim2.softmax(dim=-1)
            out2 = einsum('b n h i j, b n h j d -> b n h i d', attn2, v2)
            out2 = rearrange(out2, 'b n h mm d -> b n mm (h d)')
            out2 = out2.permute(0, 2, 1, 3)

            # 两分支通道拼接 [b,n,mm,c]，投影回原通道数并还原成 [b,h,w,c]。
            out = torch.cat([out1,out2],dim=-1).contiguous()
            out = self.to_out(out)
            out = rearrange(out, 'b (h w) (b0 b1) c -> b (h b0) (w b1) c', h=h // w_size[0], w=w // w_size[1],
                            b0=w_size[0])
        return out

# HSAB = 一个 Transformer block：
# PreNorm(MSA) + 残差 → PreNorm(FFN) + 残差。
# 内部在 NHWC 上算，进出各转置一次（输入输出都是 [b,c,h,w]）。
class HSAB(nn.Module):
    def __init__(
            self,
            dim,
            window_size=(8, 8),
            dim_head=64,
            heads=8,
            num_blocks=2,
    ):
        super().__init__()
        self.blocks = nn.ModuleList([])
        for _ in range(num_blocks):
            self.blocks.append(nn.ModuleList([
                PreNorm(dim, HS_MSA(dim=dim, window_size=window_size, dim_head=dim_head, heads=heads, only_local_branch=(heads==1))),
                PreNorm(dim, FeedForward(dim=dim))
            ]))

    def forward(self, x):
        """
        x: [b,c,h,w]
        return out: [b,c,h,w]
        """
        x = x.permute(0, 2, 3, 1)
        for (attn, ff) in self.blocks:
            x = attn(x) + x
            x = ff(x) + x
        out = x.permute(0, 3, 1, 2)
        return out

# FFN：1×1 升维 → 3×3 深度卷积（只在空间混，不跨通道）→ 1×1 降维。
# 用卷积代替全连接，保留 2D 结构且参数更少。
class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim * mult, 1, 1, bias=False),
            GELU(),
            nn.Conv2d(dim * mult, dim * mult, 3, 1, 1, bias=False, groups=dim * mult),
            GELU(),
            nn.Conv2d(dim * mult, dim, 1, 1, bias=False),
        )

    def forward(self, x):
        """
        x: [b,h,w,c]
        return out: [b,h,w,c]
        """
        out = self.net(x.permute(0, 3, 1, 2))
        return out.permute(0, 2, 3, 1)

# HST = Half-Shuffle Transformer，DAUHST 的去噪主干（U 形 3 尺度）。
# 输入 32 通道（28 高光谱 + 3 RGB + 1 噪声水平 β）：
#   编码：2 次 HSAB + 4×4/s2 卷积下采样（28→56→112）
#   瓶颈：1 个 HSAB
#   解码：2 次 ConvTranspose2d(k=2,s=2) + 1×1 融合 + HSAB
#   输出：3×3 映射回 28 通道，再加输入前 28 通道的全局残差
class HST(nn.Module):
    def __init__(self, in_dim=28, out_dim=28, dim=28, num_blocks=[1,1,1]):
        super(HST, self).__init__()
        self.dim = dim
        self.scales = len(num_blocks)

        # Input projection
        self.embedding = nn.Conv2d(in_dim, self.dim, 3, 1, 1, bias=False)

        # Encoder
        # 编码层：每级先 HSAB 再 stride=2 的 4×4 卷积，通道翻倍。
        # heads = dim_scale // dim，即 1 / 2 / 4，配合 HS_MSA 的通道劈半。
        self.encoder_layers = nn.ModuleList([])
        dim_scale = dim
        for i in range(self.scales-1):
            self.encoder_layers.append(nn.ModuleList([
                HSAB(dim=dim_scale, num_blocks=num_blocks[i], dim_head=dim, heads=dim_scale // dim),
                nn.Conv2d(dim_scale, dim_scale * 2, 4, 2, 1, bias=False),
            ]))
            dim_scale *= 2

        # Bottleneck
        # 瓶颈：分辨率 64×64、通道 112、heads=4。
        self.bottleneck = HSAB(dim=dim_scale, dim_head=dim, heads=dim_scale // dim, num_blocks=num_blocks[-1])

        # Decoder
        # 解码层：转置卷积上采样 → 与同级编码特征 concat → 1×1 压回半通道 → HSAB。
        self.decoder_layers = nn.ModuleList([])
        for i in range(self.scales-1):
            self.decoder_layers.append(nn.ModuleList([
                nn.ConvTranspose2d(dim_scale, dim_scale // 2, stride=2, kernel_size=2, padding=0, output_padding=0),
                nn.Conv2d(dim_scale, dim_scale // 2, 1, 1, bias=False),
                HSAB(dim=dim_scale // 2, num_blocks=num_blocks[self.scales - 2 - i], dim_head=dim,
                     heads=(dim_scale // 2) // dim),
            ]))
            dim_scale //= 2

        # Output projection
        self.mapping = nn.Conv2d(self.dim, out_dim, 3, 1, 1, bias=False)

        #### activation function
        self.apply(self._init_weights)

    # 只对 Linear / LayerNorm 做初始化，卷积走 PyTorch 默认 Kaiming。
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        """
        x: [b,c,h,w]
        return out:[b,c,h,w]
        """

        # 先 reflect padding 到 16 的倍数（8×8 窗口 + 两次下采样要求），
        # 记下原始尺寸，最后裁回去。
        b, c, h_inp, w_inp = x.shape
        hb, wb = 16, 16
        pad_h = (hb - h_inp % hb) % hb
        pad_w = (wb - w_inp % wb) % wb
        x = F.pad(x, [0, pad_w, 0, pad_h], mode='reflect')

        # Embedding
        fea = self.embedding(x)
        x = x[:,:28,:,:]

        # Encoder
        fea_encoder = []
        for (HSAB, FeaDownSample) in self.encoder_layers:
            fea = HSAB(fea)
            # fea = checkpoint(HSAB, fea)
            fea_encoder.append(fea)
            fea = FeaDownSample(fea)

        # Bottleneck
        fea = self.bottleneck(fea)
        # fea = checkpoint(self.bottleneck, fea)

        # Decoder
        for i, (FeaUpSample, Fution, HSAB) in enumerate(self.decoder_layers):
            fea = FeaUpSample(fea)
            fea = Fution(torch.cat([fea, fea_encoder[self.scales-2-i]], dim=1))
            fea = HSAB(fea)
            # fea = checkpoint(HSAB, fea)

        # Mapping
        out = self.mapping(fea) + x
        return out[:, :, :h_inp, :w_inp]

# def A(x,Phi):
#     temp = x*Phi
#     y = torch.sum(temp,1)
#     return y
#
# def At(y,Phi):
#     temp = torch.unsqueeze(y, 1).repeat(1,Phi.shape[1],1,1)
#     x = temp*Phi
#     return x

# 前向测量算子 A(·)：x [b,28,256,256] → y [b,256,310]
#   ① 沿宽度做色散位移（第 i 波段右移 2i 列）→ 310 宽
#   ② 乘编码孔径掩膜 Phi
#   ③ 沿波段求和，得到 2D 测量
# output 是复用的 310 宽缓冲区，避免每阶段重新分配显存。
def A(x,Phi, output):
    x = shift_torch(x, 2, None, output)
    temp = x*Phi
    y = torch.sum(temp,1)
    # print(y.shape,'y')
    return y

# 伴随算子 A^T(·)：y [b,256,310] → x [b,28,256,256]
#   ① 把 2D 测量复制到 28 个波段
#   ② 乘同一掩膜 Phi
#   ③ 反向位移（第 i 波段左移 2i 列），裁回 256 宽
def At(y,Phi, output1):
    temp = torch.unsqueeze(y, 1).repeat(1,Phi.shape[1],1,1)
    x = temp*Phi
    x = shift_back_torch(x, 2, None, output1)
    # print(x.shape,'x')
    return x

# 旧版位移实现：torch.roll 是循环移位，边界会「绕回」另一侧，
# 与真实色散不符；当前未被调用（调用处已注释），仅作对照保留。
def shift_3d(inputs,step=2):
    [bs, nC, row, col] = inputs.shape
    for i in range(nC):
        inputs[:,i,:,:] = torch.roll(inputs[:,i,:,:], shifts=step*i, dims=2)
    return inputs

# 对应的反向循环移位，同样未使用。
def shift_back_3d(inputs,step=2):
    [bs, nC, row, col] = inputs.shape
    for i in range(nC):
        inputs[:,i,:,:] = torch.roll(inputs[:,i,:,:], shifts=(-1)*step*i, dims=2)
    return inputs

# def PseudoInverse(srf, rgb):
#     #srf = srf/srf.max()
#     #print(srf.shape,'srf')
#     srf = srf.permute(0, 2, 1)
#     #print(srf,'srf')
#     B, C, _ = srf.shape
#     B, c, H, W = rgb.shape
#     rgb = rgb.reshape(B, c, H*W)
# [待核对] ZKSA 没有对 srf 做归一化（对比 ZKSI.py 的 srf/srf.max()）。
# 若 srf 幅值不是 O(1)，b1 = I + SS^T/α1 会明显偏离，
# RGB 闭式解退化为一步梯度，两版结果不可直接比。
#     srf_T = srf.permute(0, 2, 1)   # (5, 3, 28)
#     # A = torch.inverse(srf_T@srf)   # (5, 3, 3)
#     A = torch.inverse(srf_T @ srf)
#     #print(A,'A')
#     out = (srf@A)@rgb
#     return out.reshape(B, C, H, W)

# PE（参数估计模块）：一次前向给出全部阶段的三组标量。
#   1×1 Conv → 3×3 stride2 Conv → 全局平均池化 → 3 层 MLP → Softplus
# out_nc = 3K，沿通道切成 α1 / α2 / β 三段，每段 K 个正数。
# 注意构造函数默认 in_nc=29，本文件实际传 in_nc=28（fution 的输出通道）。
class HyPaNet(nn.Module):
    def __init__(self, in_nc=29, out_nc=9, channel=64):
        super(HyPaNet, self).__init__()
        self.fution = nn.Conv2d(in_nc, channel, 1, 1, 0, bias=True)
        self.down_sample = nn.Conv2d(channel, channel, 3, 2, 1, bias=True)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
                nn.Conv2d(channel, channel, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel, channel, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel, out_nc, 1, padding=0, bias=True),
                nn.Softplus())
        self.relu = nn.ReLU(inplace=True)
        self.out_nc = out_nc

    def forward(self, x):
        x = self.down_sample(self.relu(self.fution(x)))
        x = self.avg_pool(x)
        x = self.mlp(x) + 1e-6
        return x[:,:self.out_nc//3,:,:], x[:,self.out_nc//3:2*(self.out_nc//3),:,:], x[:,2*(self.out_nc//3):,:,:]

# 早期版本：逐波段平移，直接在 cuda 上分配，未被调用。
def shift(inputs, step=2):
    [bs, nC, row, col] = inputs.shape
    output = torch.zeros(bs, nC, row, col + (nC - 1) * step).cuda().float()
    for i in range(nC):
        output[:, i, :, step * i:step * i + col] = inputs[:, i, :, :]
    return output

# 色散位移（可复用缓冲版）：
#   [b,28,256,256] → [b,28,256,310]
# step>0 表示右移：第 i 波段整体右移 step*i 列，左侧补零。
# 传入 output 时复用同一块显存（先清零），否则新分配。
# 注意 torch.zeros(...).cuda() 写死了设备。
def shift_torch(inputs, step=2, index_tensor=None, output=None):  # [1, 28, 256, 256] -> [1, 28, 256, 310]
    """
    :param inputs: b,c,h,w x_cube
    :param step: 1 right,-1 left
    :param index_tensor: shift location index
    :param output: output variable handle
    :return: output
    """
    [bs, nC, row, col] = inputs.shape
    new_col = col + abs(step) * (nC - 1)
    # print(inputs.shape,'in')
    if output is None:
        output = torch.zeros(bs, nC, row, new_col).cuda()
    else:
        output = output * 0
    if index_tensor is None:
        for i in [j for j in range(nC)]:
            if step < 0:
                output[:, i, :, new_col - i * abs(step) - col:new_col - i * abs(step)] = inputs[:, i, :, :]
            else:
                output[:, nC - i - 1, :, new_col - i * abs(step) - col:new_col - i * abs(step)] = inputs[:, nC - i - 1,
                                                                                                  :, :]
    else:
        output[index_tensor] = inputs.reshape(-1)

    # print(output.shape, 'ou')
    return output

# 反向位移（伴随）：
#   [b,28,256,310] → [b,28,256,256]
# 第 i 波段取 [col-2i-256 : col-2i]，等价于左移 2i 列后裁掉边缘。
def shift_back_torch(inputs, step=2, index_tensor=None, output=None):
    """
    :param inputs: b,c,h,w x_cube
    :param step: 1 right,-1 left
    :param index_tensor: shift back location index
    :param output: output variable handle
    :return: output
    """
    [bs, nC, row, col] = inputs.shape
    # print("debug",bs, nC, row, col)
    new_col = col - abs(step) * (nC - 1)
    if output is None:
        output = torch.zeros(bs, nC, row, new_col).cuda()
    else:
        output = output * 0
    # print("debug output",output.shape)
    # print("debug index", index_tensor[0].shape)
    if index_tensor is None:
        for i in range(nC):
            if step < 0:
                output[:, i, :, :] = inputs[:, i, :, col - i * abs(step) - new_col:col - i * abs(step)]
            else:
                output[:, nC - i - 1, :, :] = inputs[:, nC - i - 1, :,
                                              col - i * abs(step) - new_col:col - i * abs(step)]
    else:
        return inputs[index_tensor].reshape(output.shape)
    return output



# ZKSA：把上面的算子组装成 K 阶段展开网络。
# 输入 y、Phi、rgb、srf；输出重建高光谱 [b,28,256,256]。
# 每阶段：D_R（RGB 闭式解）→ D_C（CASSI 数据项）→ P（HST 去噪）。
# 论文贡献只在前两步；P 原样沿用 DAUHST，所以参数量与基线一致。
class ZKSA(nn.Module):

    def __init__(self, num_iterations=3):
        super(ZKSA, self).__init__()
        # PE：输入 fution 后的 28 通道特征，输出 3K 个标量。
        self.para_estimator = HyPaNet(in_nc=28, out_nc=num_iterations*3)
        # 融合层：59 = 28（y_shift）+ 28（Phi）+ 3（rgb）→ 28 通道。
        self.fution = nn.Conv2d(59, 28, 1, padding=0, bias=True)
        self.num_iterations = num_iterations
        # K 个去噪器，逐阶段独立（不共享权重）。
        self.denoisers = nn.ModuleList([])
        for _ in range(num_iterations):
            self.denoisers.append(
                HST(in_dim=32, out_dim=28, dim=28, num_blocks=[1,1,1]),
            )
    # 初始化：给出 z^(0)、x^(0) 与三组参数。
    # 要点：
    #   · y 先做 y/nC*2 的缩放——只用于这里的初始化和 PE 输入，
    #     forward 的数据项仍用原始 y（两处尺度不一致，见下）
    #   · y_shift 不是简单复制：第 i 通道取 y 的 [2i, 2i+256) 列放到同一位置，
    #     正好落在 x_i 的色散坐标上（y[c] 中 x_i 的贡献在 c-2i）
    #   · rgb 右侧补零到 310 宽，才能与 y_shift / Phi 对齐
    def initial(self, y, Phi, rgb):
        """
        :param y: [b,256,310]
        :param Phi: [b,28,256,310]
        :return: temp: [b,28,256,310]; alpha: [b, num_iterations]; alpha2: [b, num_iterations]; beta: [b, num_iterations]
        """
        nC, step = 28, 2
        # [待核对] 经验缩放：把测量压到 1/14。y 是局部变量，不会传回 forward，
        # 所以后面 n = mu1*y - Phi_z 仍用原始尺度。
        y = y / nC * 2
        #print(y.shape, 'y')

        bs,row,col = y.shape
        y_shift = torch.zeros(bs, nC, row, col).cuda().float()
        for i in range(nC):
            # 逐波段：把 y 的第 [2i, 2i+256) 列写进第 i 通道的同一列区间。
            y_shift[:, i, :, step * i:step * i + col - (nC - 1) * step] = y[:, :, step * i:step * i + col - (nC - 1) * step]
        # print(y_shift,'y_shift')
        #rgb_h = PseudoInverse(srf, rgb)
        # print(rgb_h,'rgb_h')
        # print(rgb_h.shape,'1')
        #rgb_h = shift(rgb_h)
        # print(rgb_h, 'rgb_h1')
        # print(rgb_h.shape,'2')
        # 310 = 256 + 2×(28-1)，即色散后的宽度；RGB 只有 256 宽，右侧补零对齐。
        rgb_h = F.pad(rgb, [0, 310 - 256, 0, 0], mode='constant', value=0)

        # 首次融合，得到 310 宽的高光谱估计 z（仍在色散坐标下）。
        z = self.fution(torch.cat([y_shift, Phi, rgb_h], dim=1))
        # print(z.shape, 'z')  [5, 28, 256, 310]
        output = z

        z = shift_back_torch(z)
        # print(z.shape, 'z')  [5, 28, 256, 256]
        x = z
        output1 = x
        # x = shift_back_3d(z) # =====================
        # print(x,'x')
        # [可优化] 这里又把同样的 59 通道特征过了一遍 fution，与上面 z 的计算重复；
        # 直接复用 z 即可，能省一次 59→28 卷积。
        alpha1, alpha2, beta = self.para_estimator(self.fution(torch.cat([y_shift, Phi, rgb_h], dim=1)))
        return output, output1, z, x, alpha1, alpha2, beta

    # 主流程（3 阶段展开）：
    #   1. initial 得 x^(0)、z^(0)、α1/α2/β
    #   2. 每阶段：RGB 闭式解 → CASSI 数据项 → 去噪
    #   3. 返回最后一次去噪结果
    def forward(self, y, input_mask=None, rgb=None, srf=None):
        """
        :param y: [b,256,310]
        :param Phi: [b,28,256,310]
        :param Phi_PhiT: [b,256,310]
        :return: z_crop: [b,28,256,256]
        """
        Phi, Phi_s = input_mask
        rgb_in = rgb
        # print(srf,'1')
        # srf = srf/srf.max()
        # print(srf, '2')
        # print(srf.shape,'srf')
        srf_T = srf.permute(0, 2, 1)
        # output / output1 是 A、A^T 复用的缓冲区；z、x 是初值；后三个是 3K 个参数。
        output, output1, z, x, alpha1s, alpha2s, betas = self.initial(y, Phi, rgb_in)
        B, c, H, W = rgb_in.size()
        rgb_in = rgb_in.reshape(B, c, H * W)
        # print(rgb_in.shape, 'rgb')
        # 逐阶段展开。
        for i in range(self.num_iterations):
            # 取出第 i 阶段的三个标量，形状 [b,1,1,1]。
            alpha1, alpha2, beta = alpha1s[:, i:i + 1, :, :], alpha2s[:, i:i + 1, :, :], betas[:, i:i + 1, :, :]
            # α1 每阶段只有 1 个通道，sum(dim=1) 就是它本身；
            # 写成求和只为兼容将来多通道的版本。
            alpha11 = torch.sum(alpha1, 1)
            # μ = α1 + α2：两个数据项的权重之和，作为近端项的系数。
            mu = alpha1 + alpha2
            # μ1 同样退化为 μ（单通道），用作 CASSI 项的预条件分母。
            mu1 = torch.sum(mu, 1)

            # 展平成 [b,28,H*W]，后面全是逐像素 3×3 和逐元素运算。
            B, nC, H, W = x.shape
            x = x.reshape(B, nC, H * W)
            # print(torch.inverse(srf_T @ srf + alpha11),'torch.inverse(srf_T @ srf + alpha11)')
            # RGB 数据项闭式解（Woodbury）：
            #   x_r = (α1 I + S^T S)^-1 (α1 x + S^T rgb)
            #       = x + S^T rgb/α1 − S^T B S S^T rgb/α1² − S^T B S x/α1
            #   B = (I + S S^T / α1)^-1，只有 3×3，逐像素求逆。
            # 下面 b1→b2 求 B；b3→b4 是第一修正项；c1→c2 是第二修正项；d1→d2 是 S^T rgb/α1。
            b1 = torch.div(srf@srf_T + alpha11,alpha11)
            # 3×3 求逆。α1 很小时（Softplus 可到 1e-6）b1 条件数会很大，fp32 有精度风险。
            b2 = torch.inverse(b1)
            b3 = srf_T@b2@srf@srf_T@rgb_in
            b4 = b3/(alpha11*alpha11)
            c1 = srf_T@b2@srf@x
            c2 = c1/alpha11
            # print(c2,'c2')
            # print(b4,'b4')
            # print(b4.shape,'b4')
            d1 = srf_T@rgb_in
            d2 = d1/alpha11
            # 闭式解组装：x_r = x + S^T rgb/α1 − 第一修正 − 第二修正。
            xr = d2 + x - b4 -c2
            #print(xr,'e')
            #print(b3,'b3')
            # print(b2,'b2')
            #print(torch.div(srf@srf_T + alpha11,alpha11))

            # xr = (torch.inverse(srf_T @ srf + alpha11)) @ (srf_T @ rgb_in + alpha11 * x)  # 应该在哪一步进行归一化
            #print(xr,'xr')
            # xr = (xr - xr.min()) / (xr.max() - xr.min())
            xr = xr.reshape(B, nC, H, W)
            # xr = shift(xr)

            # 进入 CASSI 数据项：m = α1 x_r + α2 z，两个数据项解的组合（未除以 μ）。
            m = alpha1*xr + alpha2*z
            # A(m)：把当前估计色散、乘掩膜、沿波段求和，得到预测的 2D 测量。
            Phi_z = A(m, Phi, output)
            # [待核对] 这里的 y 是 forward 传入的原始测量，没有 initial 里的 /14 缩放。
            n = mu1 * y - Phi_z
            # CASSI 项分母：Φ^TΦ 对角（各波段掩膜平方和 Phi_s），
            # 所以只要 Φ/μ 与 1/(μ+Phi_s) 两套逐元素系数，不用矩阵求逆。
            Phi1 = torch.div(Phi, mu)

            # 闭式更新：
            #   x = (α1 x_r + α2 z)/μ + (1/μ) Φ^T (μ y − A(m)) / (μ + Φ_s)
            # 第一项是近端目标，第二项是 CASSI 保真项的修正。
            x = (alpha1/mu * xr) + (alpha2/mu * z) + At(torch.div(n,mu1+Phi_s), Phi1, output1)
            # x1 = shift_back_3d(x)
            # x = x1[:, :, :, 0:256]

            # β 广播成 [b,1,H,W] 的噪声水平图，作为去噪器的条件输入。
            beta_repeat = beta.repeat(1,1,x.shape[2], x.shape[3])
            # 去噪器输入 32 通道 = 28（x）+ 3（rgb）+ 1（β）；
            # HST 原样沿用 DAUHST，没有 DTDU 专属结构。
            z = self.denoisers[i](torch.cat([x, rgb, beta_repeat],dim=1))
            # if i<self.num_iterations-1:
            #     z = shift_3d(z)
            # print(z,'z')
        # z 每次去噪后已是 256 宽，这个切片是冗余的（不影响结果）。
        return z[:, :, :, 0:256]



