# =============================================================================
# ZKSI.py —— DTDU 展开网络的「In2SET 先验」版本
#
# 论文：Data-term-decoupled unfolding for dual-camera compressive
#       hyperspectral imaging（Optics & Laser Technology, 2026）
#
# 与 ZKSA.py 的关系：
#       · 求解器、初始化、PE、A/At、shift 逐行相同
#       · 先验网络换成 In2SET（内外部相似 Transformer）
#       · RGB 不再只拼 3 通道，而是先提 14/28/56 三层特征金字塔逐级注入
#       · srf 做了 /max() 归一化（ZKSA 没有，两版数据项尺度因此不同）
#       参数量约 9.70 M，相比 DAUHST 版多出的部分全在先验侧。
#
# 记号同 ZKSA.py。
# =============================================================================
import torch
from torch import einsum
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import math
import warnings
from torch.utils.checkpoint import checkpoint


# 截断正态初始化，同 ZKSA.py。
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
# 基础多头注意力：q/k/v 已是 token 序列 [b,n,c]，内部转 [b,h,n,d]；
# 位置编码按 [1,heads,seq,seq] 学习。
class Attention(nn.Module):
    def __init__(self, inner_dim, seq_l, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        self.inner_dim = inner_dim
        self.num_heads = num_heads
        head_dim = inner_dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.positional_encoding2 = nn.Parameter(torch.Tensor(1, num_heads, seq_l, seq_l))
        trunc_normal_(self.positional_encoding2)

    def forward(self, q,k,v,):
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.num_heads), (q, k, v))
        q = q * self.scale
        sim = einsum('b h i d, b h j d -> b h i j', q, k)
        # print(sim.shape,'sim')
        sim = sim + self.positional_encoding2
        attn = sim.softmax(dim=-1)
        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b  n (h d)', h=self.num_heads)
        return out

# CRW（跨分支重加权）：不是完整注意力矩阵，而是逐 token 算 q、k 的余弦相似度
# [b,h,n]，再乘到 v 上——只做通道级重标定，复杂度 O(n)。
class InterAttention(Attention):
    def forward(self, q, k, v,):
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.num_heads), (q, k, v))
        q = q.transpose(2, 3)
        k = k.transpose(2, 3)
        # print(q.shape,'q')
        # print(k.shape, 'k')
        cosine_similarity = torch.einsum('b h d n,b h d n->b h n', q, k) / (
                torch.norm(q, dim=2) * torch.norm(k, dim=2))
        # print(cosine_similarity.shape,'cosine_similarity')
        cosine_similarity = cosine_similarity.unsqueeze(-1)
        # print(cosine_similarity.shape, 'cosine_similarity1')
        # print(v.shape,'v')
        out = cosine_similarity * v
        # print(out.shape,'out')
        out = rearrange(out, 'b h n d -> b  n (h d)', h=self.num_heads)
        # print(out.shape,'out11')
        return out

# MHA-C（通道注意力）：输入 [b,c,n]（注意 n 是通道数），
# rearrange 成 'b (h d) n -> b h n d' 后把「通道」当序列维，
# 相当于在 14 个光谱通道之间做注意力。
class InnerAttentionColor(Attention):
    def forward(self, q, k, v,):
        q, k, v = map(lambda t: rearrange(t, 'b (h d) n  -> b h n d', h=self.num_heads), (q, k, v))
        q = q * self.scale
        sim = einsum('b h i d, b h j d -> b h i j', q, k)
        sim = sim + self.positional_encoding2
        attn = sim.softmax(dim=-1)
        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b (h d) n ', h=self.num_heads)
        return out

# In2MA：In2SET 的基本块，三路并用——
# MHA-S（窗口内空间注意力）、MHA-C（通道注意力）、CRW（余弦重加权）。
# pan 分支提供 RGB 的高频细节，x 分支提供高光谱特征。
class In2MA(nn.Module):
    def __init__(
            self,
            num_heads,
            window_size,
            spa_dim,
            spa_inner_dim,
            shift=False,
            spa_local=True
    ):
        super().__init__()

        self.window_size = window_size
        self.shift = shift
        self.num_heads = num_heads
        self.spa_local = spa_local

        # pan 侧只出 q、k（14→14）；x 侧出 v（28→28），以及给 MHA-C 的 q/k（28→14）。
        self.pan_to_q = nn.Linear(spa_dim // 2, spa_inner_dim // 2, bias=False)
        self.pan_to_k = nn.Linear(spa_dim // 2, spa_inner_dim // 2, bias=False)
        self.x_to_v1 = nn.Linear(spa_dim, spa_inner_dim, bias=False)
        self.x_to_v2 = nn.Linear(spa_dim, spa_inner_dim, bias=False)
        self.x_to_k2 = nn.Linear(spa_dim, spa_inner_dim // 2, bias=False)

        # 两路输出拼接后投影回 28 通道；inter_out 再把 CRW 的结果投回 28。
        self.inner_out = nn.Linear(spa_inner_dim, spa_dim, bias=False)
        self.inter_out = nn.Linear(spa_inner_dim, spa_dim, bias=False)

        self.x_to_q1_color = nn.Linear(spa_dim, spa_inner_dim//2, bias=False)
        self.x_to_k1_color = nn.Linear(spa_dim, spa_inner_dim//2, bias=False)

        # heads==1 时走窗口内 local（第一尺度 28 通道）；其余尺度走跨窗口 non-local。
        # 位置编码长度按 256//heads 反推——隐含 256×256、3 尺度、28 波段。
        if self.spa_local:
            # MHA-S
            self.inner_atten = Attention(inner_dim=spa_inner_dim, seq_l=self.window_size[0] * self.window_size[1],
                                         num_heads=num_heads)
            # MHA-C
            self.inner_atten_color = InnerAttentionColor(inner_dim=self.window_size[0] * self.window_size[1],
                                                         seq_l=spa_inner_dim // 2,
                                                         num_heads=num_heads)
            # CRW
            self.inter_atten = InterAttention(inner_dim=spa_inner_dim, seq_l=self.window_size[0] * self.window_size[1],
                                              num_heads=num_heads)


        else:
            h, w = 256 // num_heads, 256 // num_heads
            h_num, w_num = (h // self.window_size[0]), (w // self.window_size[1])
            # MHA-S
            self.inner_atten = Attention(inner_dim=spa_inner_dim, seq_l=h_num*w_num,
                                         num_heads=num_heads)
            # MHA-C
            self.inner_atten_color = InnerAttentionColor(inner_dim=self.window_size[0] * self.window_size[1],
                                                         seq_l=spa_inner_dim // 2,
                                                         num_heads=num_heads)
            # CRW
            self.inter_atten = InterAttention(inner_dim=spa_inner_dim, seq_l=h_num * w_num,
                                              num_heads=num_heads)

    # x [b,c,h,w]，pan_feature [b,c/2,h,w]；先按窗口重排成 token。
    def forward(self,x,pan_feature):
        """
        x: [b,c,h,w]
        pan_feature:[b,c//2,h,w]
        """
        b,c1,h,w = x.shape


        w_size = self.window_size
        h_num, w_num = (h // w_size[0]), (w // w_size[1])


        # local：每个 8×8 窗口内的 64 个像素当 token。
        if self.spa_local:
            # prepare_token
            pan_fea = rearrange(pan_feature, "b c (h_num hl) (w_num wl) -> (b h_num w_num) (hl wl) c",h_num=h_num,w_num=w_num)
            x_fea = rearrange(x, "b c (h_num hl) (w_num wl) -> (b h_num w_num) (hl wl) c",h_num=h_num,w_num=w_num)
            # atten
            x_fea = self.In2Atten(pan_fea, x_fea)
            out = rearrange(
                x_fea, "(b h_num w_num) (hl wl) c -> b c (h_num hl) (w_num wl)",
                h_num=h_num,
                w_num=w_num,
                hl=w_size[0],
                wl=w_size[1],
            )
        else:
            # prepare_token
            pan_fea = rearrange(pan_feature, "b c (h_num hl) (w_num wl) -> (b hl wl) (h_num w_num) c", h_num=h_num,
                                  w_num=w_num)
            x_fea = rearrange(x, "b c (h_num hl) (w_num wl) -> (b hl wl) (h_num w_num) c", h_num=h_num, w_num=w_num)
            # Apply Attention
            x_fea = self.In2Atten(pan_fea, x_fea)
            out = rearrange(
                x_fea, "(b hl wl) (h_num w_num) c -> b c (h_num hl) (w_num wl)",
                h_num=h_num,
                w_num=w_num,
                hl=w_size[0],
                wl=w_size[1],
            )
        return out

    # 三路注意力的具体装配。
    def In2Atten(self, pan, x):

        pan_q = self.pan_to_q(pan)
        pan_k = self.pan_to_k(pan)
        x_v1 = self.x_to_v1(x)


        # 按「通道」切 v（最后一维）：前 14 → 空间分支，后 14 → 通道分支。
        # 别看错维度——这是 [b,n,c]，切的是 c 不是 n。
        x_v1_pan = x_v1[:, :, :x_v1.shape[-1] // 2]
        x_v1_color = x_v1[:, :, x_v1.shape[-1] // 2:]
        # MHA-S：pan 提供 q/k，x 的 v 做窗口内空间注意力。
        out_pan = self.inner_atten(pan_q, pan_k, x_v1_pan)
        # MHA-C
        # MHA-C：x 自己出 q/k，在通道维做注意力。
        x_q1_color = self.x_to_q1_color(x)
        x_k1_color = self.x_to_k1_color(x)
        out_color = self.inner_atten_color(x_q1_color, x_k1_color, x_v1_color)
        # MHA-S
        # 两路拼回 28 通道并投影，作为 CRW 的输入特征。
        out = self.inner_out(torch.cat([out_pan,out_color],dim=-1))
        # CRW：用 pan_q 与 x_k2 的余弦相似度给 v2 加权，再投回 28 通道。
        x_v2 = self.x_to_v2(out)
        x_k2 = self.x_to_k2(out)
        # CRW
        out = self.inter_atten(pan_q, x_k2, x_v2)
        out = self.inter_out(out)
        return out
# 与 PreNorm 对应，但 In2SET 用 BatchNorm2d（依赖 batch 统计，小 batch 训练会不稳）。
class BatchNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.BatchNorm2d(dim)
    def forward(self,x,*args, **kwargs):
        x = self.norm(x)
        return self.fn(x, *args, **kwargs)


class GELU(nn.Module):
    def forward(self, x):
        return F.gelu(x)

# FFN 直接在 NCHW 上做：1×1 → 3×3 深度卷积 → 1×1。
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
        x: [b c h w]
        return out: [b c h w]
        """
        out = self.net(x)
        return out

# In2SET block：attn(x, pan) + x → FFN(x) + x；输入输出都是 [b,c,h,w]。
class In2AB(nn.Module):
    def __init__(self,dim,h,w,
            window_size=(8, 8),
            dim_head=64,
            heads=8,
            num_blocks=2,):
        super().__init__()
        self.blocks = nn.ModuleList([])
        spa_dim = dim
        for _ in range(num_blocks):
            self.blocks.append(nn.ModuleList([
                BatchNorm(
                    dim,
                    In2MA(
                        spa_dim=spa_dim,
                        spa_inner_dim=dim_head*heads,
                        num_heads=heads,
                        window_size=window_size,
                        spa_local=(heads==1)
                    )
                ),
                BatchNorm(dim, FeedForward(dim=dim))
            ]))

    def forward(self, x,pan_feature):
        """
        x: [b,c,h,w]
        x: [b,c//2,h,w]
        return out: [b,c,h,w]
        """
        for (attn, ff) in self.blocks:
            x = attn(x,pan_feature) + x
            x = ff(x) + x
        return x

# RGB 特征金字塔：3 层（7×7 + 3×3 卷积，两次 maxpool 下采样），
# 输出 14/28/56 通道，分别对齐 In2SET 的三个尺度。
class RGBFeatureExTractor(nn.Module):
    def __init__(self, in_channel, out_channels=[10, 20, 40]):
        super().__init__()
        self.extractors = nn.ModuleList([])
        self.extractors.append(
            nn.Sequential(
                CBR(nn.Conv2d(in_channels=in_channel, out_channels=out_channels[0],kernel_size=7,stride=1,padding=3)),
                CBR(nn.Conv2d(in_channels=out_channels[0], out_channels=out_channels[0],kernel_size=3,stride=1,padding=1)),
            )
        )
        # 后两层：2×2 最大池化下采样 + 两个 3×3 卷积。
        for i in range(2):
            self.extractors.append(
                nn.Sequential(
                    nn.MaxPool2d(2, stride=2),
                    CBR(nn.Conv2d(in_channels=out_channels[i + 0], out_channels=out_channels[i + 1],kernel_size=3,stride=1,padding=1)),
                    CBR(nn.Conv2d(in_channels=out_channels[i + 1], out_channels=out_channels[i + 1],kernel_size=3,stride=1,padding=1)),
                )
            )

    def forward(self, x):
        Qs = []
        for extractor in self.extractors:
            #print(x,'xxxxxxxxxxxxxxxxxx')
            x = extractor(x)
            # print(x,'xxxxxxxxxxxxxxxxxx')
            Qs.append(x)
        return Qs
# In2SET：U 形 3 尺度主干，比 HST 多一路 pan 条件输入。
# 每级 In2AB(dim, h, w) 里的 h、w 传进去后并未使用（死参数）。
class In2SET(nn.Module):
    def __init__(self, in_dim=28, out_dim=28, dim=28,H=None,W=None, num_blocks=[1,1,1]):
        super(In2SET, self).__init__()
        self.dim = dim
        self.scales = len(num_blocks)



        # Input projection
        # 输入 32 → 28 通道；前 28 通道留作全局残差。
        self.embedding = nn.Conv2d(in_dim, self.dim, 3, 1, 1, bias=False)

        # Encoder
        # 编码：28→56→112，heads=1/2/4，pan 依次用 14/28/56 通道。
        self.encoder_layers = nn.ModuleList([])
        dim_scale = dim
        h = H
        w = W

        for i in range(self.scales-1):
            self.encoder_layers.append(nn.ModuleList([
                In2AB(dim=dim_scale, h=h, w=w, num_blocks=num_blocks[i], dim_head=dim, heads=dim_scale // dim),
                nn.Conv2d(dim_scale, dim_scale * 2, 4, 2, 1, bias=False),
            ]))
            dim_scale *= 2
            h = h // 2
            w = w // 2

        # Bottleneck
        self.bottleneck = In2AB(dim=dim_scale, h=h, w=w, dim_head=dim, heads=dim_scale // dim, num_blocks=num_blocks[-1])

        # Decoder
        # 解码：转置卷积 + 1×1 融合 + In2AB。
        self.decoder_layers = nn.ModuleList([])
        for i in range(self.scales-1):
            self.decoder_layers.append(nn.ModuleList([
                nn.ConvTranspose2d(dim_scale, dim_scale // 2, stride=2, kernel_size=2, padding=0, output_padding=0),
                nn.Conv2d(dim_scale, dim_scale // 2, 1, 1, bias=False),
                In2AB(dim=dim_scale // 2, h=h, w=w, num_blocks=num_blocks[self.scales - 2 - i], dim_head=dim,
                      heads=(dim_scale // 2) // dim),
            ]))
            dim_scale //= 2
            h = h * 2
            w = w * 2

        # Output projection
        self.mapping = nn.Conv2d(self.dim, out_dim, 3, 1, 1, bias=False)

        #### activation function
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    # x [b,32,h,w]，pan_feas 是三层 RGB 特征；先 pad 到 16 的倍数。
    def forward(self, x,pan_feas):
        """
        x: [b,c,h,w]
        return out:[b,c,h,w]
        """


        b, c, h_inp, w_inp = x.shape
        hb, wb = 16, 16
        pad_h = (hb - h_inp % hb) % hb
        pad_w = (wb - w_inp % wb) % wb
        x = F.pad(x, [0, pad_w, 0, pad_h], mode='reflect')


        # Embedding
        fea = self.embedding(x)
        x = x[:,:28,:,:]

        # pan_feas = self.pan_extractors(pan)
        # Encoder
        fea_encoder = []
        for i,(SPSAB, FeaDownSample) in enumerate(self.encoder_layers):
            pan_fea = pan_feas[i]
            # print(pan_fea.shape,'pan')
            fea = SPSAB(fea,pan_fea)
            # fea = checkpoint(SPSAB, fea, pan_fea)
            fea_encoder.append(fea)
            fea = FeaDownSample(fea)

        # Bottleneck
        pan_fea = pan_feas[-1]
        fea = self.bottleneck(fea,pan_fea)
        # fea = checkpoint(self.bottleneck, fea, pan_fea)

        # 反转后去掉最后一层：解码从第二尺度往回走，pan 依次给 28、14 通道。
        pan_feas = pan_feas[::-1][1:]
        # Decoder
        for i, (FeaUpSample, Fution, SPSAB) in enumerate(self.decoder_layers):
            fea = FeaUpSample(fea)
            fea = Fution(torch.cat([fea, fea_encoder[self.scales-2-i]], dim=1))
            pan_fea = pan_feas[i]
            fea = SPSAB(fea, pan_fea)
            # fea = checkpoint(SPSAB, fea, pan_fea)

        # Mapping
        out = self.mapping(fea) + x
        return out[:, :, :h_inp, :w_inp]

# 前向测量算子 A(·)：色散位移 → 乘掩膜 → 沿波段求和。
# 与 ZKSA.py 完全相同，缓冲区 output 复用。
def A(x,Phi, output):
    x = shift_torch(x, 2, None, output)
    temp = x*Phi
    y = torch.sum(temp,1)
    # print(y.shape,'y')
    return y

# 伴随算子 A^T(·)：复制到 28 波段 → 乘掩膜 → 反向位移。
def At(y,Phi, output1):
    temp = torch.unsqueeze(y, 1).repeat(1,Phi.shape[1],1,1)
    x = temp*Phi
    x = shift_back_torch(x, 2, None, output1)
    # print(x.shape,'x')
    return x

# 旧版循环移位（roll，边界会绕回），当前未调用。
def shift_3d(inputs,step=2):
    [bs, nC, row, col] = inputs.shape
    for i in range(nC):
        inputs[:,i,:,:] = torch.roll(inputs[:,i,:,:], shifts=step*i, dims=2)
    return inputs

# 对应的反向循环移位，未使用。
def shift_back_3d(inputs,step=2):
    [bs, nC, row, col] = inputs.shape
    for i in range(nC):
        inputs[:,i,:,:] = torch.roll(inputs[:,i,:,:], shifts=(-1)*step*i, dims=2)
    return inputs

# PE：1×1 → 3×3 s2 → GAP → MLP → Softplus，输出 3K 个正标量，
# 切成 α1 / α2 / β 三段；与 ZKSA.py 相同。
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
        return x[:, :self.out_nc // 3, :, :], x[:, self.out_nc // 3:2 * (self.out_nc // 3), :, :], x[:, 2 * (
                    self.out_nc // 3):, :, :]

# class GELU(nn.Module):
#     def forward(self, x):
#         return F.gelu(x)

# CBR：Conv + BatchNorm，没有激活（GELU 被注释掉了）。
def CBR(conv:nn.Conv2d):
    """
    convolution
    BatchNorm
    ReLU
    """
    return nn.Sequential(
        conv,
        nn.BatchNorm2d(conv.out_channels),
        # GELU()
    )

# # global define
# A = None
# At = None
# shift = None
# shift_back = None
# 色散位移：[b,28,256,256] → [b,28,256,310]，第 i 波段右移 2i 列。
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


import torch


# 反向位移：[b,28,256,310] → [b,28,256,256]。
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

# ZKSI：同一套 DTDU 求解器，先验换成 In2SET。
# 输入输出与 ZKSA 相同，多一个 RGB 金字塔提特征。
class ZKSI(nn.Module):

    def __init__(self, num_iterations=3):
        super(ZKSI, self).__init__()
        # PE 输出 3K 个标量。
        self.para_estimator = HyPaNet(in_nc=28, out_nc=num_iterations * 3)
        self.fution = nn.Conv2d(59, 28, 1, padding=0, bias=True)
        self.num_iterations = num_iterations
        # K 个 In2SET 去噪器；每级都吃 RGB 金字塔的三层特征。
        self.denoisers = nn.ModuleList([])
        for _ in range(num_iterations):
            self.denoisers.append(
                In2SET(in_dim=32, out_dim=28, dim=28, H=256, W=256, num_blocks=[1, 1, 1]),
                # In2SET(in_dim=29, out_dim=28, dim=28, H=256, W=256, num_blocks=[1, 1, 1]),
            )
        # RGB 金字塔只建一次，前向时也只算一次。
        self.rgb_extractors = RGBFeatureExTractor(
            in_channel=3,
            out_channels=[c // 2 for c in [28, 28 * 2, 28 * 2 * 2]]
        )

    # 初始化：与 ZKSA.initial 相同——y 缩放、按色散坐标放回、
    # rgb 补零到 310、fution 融合、shift_back 得 x^(0)。
    def initial(self, y, Phi, rgb):
        """
        :param y: [b,256,310]
        :param Phi: [b,28,256,310]
        :return: temp: [b,28,256,310]; alpha: [b, num_iterations]; alpha2: [b, num_iterations]; beta: [b, num_iterations]
        """
        nC, step = 28, 2
        # [待核对] 同样的 /14 缩放：只影响初始化与 PE，不影响数据项里的 y。
        y = y / nC * 2
        # print(y.shape, 'y')

        bs, row, col = y.shape
        y_shift = torch.zeros(bs, nC, row, col).cuda().float()

        for i in range(nC):
            # 逐波段：把 y 的 [2i, 2i+256) 列写进第 i 通道的同一列区间。
            y_shift[:, i, :, step * i:step * i + col - (nC - 1) * step] = y[:, :,
                                                                          step * i:step * i + col - (nC - 1) * step]
        # 310 = 256 + 2×27，RGB 右侧补零对齐色散宽度。
        rgb_h = F.pad(rgb, [0, 310 - 256, 0, 0], mode='constant', value=0)

        # 首次融合得到 310 宽的高光谱估计 z。
        z = self.fution(torch.cat([y_shift, Phi, rgb_h], dim=1))
        # print(z, 'z')
        output = z
        z = shift_back_torch(z)
        x = z
        output1 = x

        # [可优化] 同样的 59 通道特征又过了一遍 fution，与 z 的计算重复。
        alpha1, alpha2, beta = self.para_estimator(self.fution(torch.cat([y_shift, Phi, rgb_h], dim=1)))
        return output, output1, z, x, alpha1, alpha2, beta

    # 主流程：五步与 ZKSA 相同，差异只在 srf 归一化和去噪器调用。
    def forward(self, y, input_mask=None, rgb=None, srf=None):
        """
        :param y: [b,256,310]
        :param Phi: [b,28,256,310]
        :param Phi_PhiT: [b,256,310]
        :return: z_crop: [b,28,256,256]
        """
        Phi, Phi_s = input_mask
        rgb_in = rgb
        # 与 ZKSA 的差异之一：这里对 srf 做全局归一化，保证 b1 量级稳定；
        # ZKSA 把等价的那行注释掉了。
        srf = srf / srf.max()
        srf_T = srf.permute(0, 2, 1)
        # 缓冲区、初值与 3K 个参数。
        output, output1, z, x, alpha1s, alpha2s, betas = self.initial(y, Phi, rgb_in)
        B, c, H, W = rgb_in.size()
        rgb_in = rgb_in.reshape(B, c, H * W)
        # print(rgb,'rgb')
        # RGB 三层特征只算一次，循环里复用。
        rgb_list = self.rgb_extractors(rgb)
        # print(rgb_list[1],'1')
        # 逐阶段展开。
        for i in range(self.num_iterations):
            # 第 i 阶段的三个标量。
            alpha1, alpha2, beta = alpha1s[:, i:i + 1, :, :], alpha2s[:, i:i + 1, :, :], betas[:, i:i + 1, :, :]
            # 单通道，等价于 α1 本身。
            alpha11 = torch.sum(alpha1, 1)
            # μ = α1 + α2。
            mu = alpha1 + alpha2
            # μ1 退化为 μ。
            mu1 = torch.sum(mu, 1)

            # 展平成 [b,28,H*W] 做逐像素运算。
            B, nC, H, W = x.shape
            x = x.reshape(B, nC, H * W)
            # RGB 数据项闭式解（Woodbury），与 ZKSA 完全一致：
            #   x_r = x + S^T rgb/α1 − S^T B S S^T rgb/α1² − S^T B S x/α1
            #   B = (I + S S^T/α1)^-1（3×3）
            b1 = torch.div(srf @ srf_T + alpha11, alpha11)
            # 3×3 求逆；α1 过小时有精度风险。
            b2 = torch.inverse(b1)
            b3 = srf_T @ b2 @ srf @ srf_T @ rgb_in
            b4 = b3 / (alpha11 * alpha11)
            c1 = srf_T @ b2 @ srf @ x
            c2 = c1 / alpha11
            d1 = srf_T @ rgb_in
            d2 = d1 / alpha11
            # 组装闭式解。
            xr = d2 + x - b4 - c2
            xr = xr.reshape(B, nC, H, W)
            # xr = shift(xr)

            # CASSI 项：m = α1 x_r + α2 z。
            m = alpha1 * xr + alpha2 * z
            # 预测测量。
            Phi_z = A(m, Phi, output)
            # [待核对] 这里用的是原始尺度的 y。
            n = mu1 * y - Phi_z
            # CASSI 项的逐元素系数。
            Phi1 = torch.div(Phi, mu)
            # 闭式更新：
            #   x = (α1 x_r + α2 z)/μ + (1/μ) Φ^T (μ y − A(m)) / (μ + Φ_s)
            x = (alpha1 / mu * xr) + (alpha2 / mu * z) + At(torch.div(n, mu1 + Phi_s), Phi1, output1)

            # β 广播成噪声水平图。
            beta_repeat = beta.repeat(1, 1, x.shape[2], x.shape[3])
            # 注意：In2SET 同时吃拼接输入（32 通道）和三层 RGB 特征。
            z = self.denoisers[i](torch.cat([x, rgb, beta_repeat], dim=1), rgb_list)
            # z = self.denoisers[i](torch.cat([x, beta_repeat], dim=1), rgb_list)

        # z 已是 256 宽，不再切片。
        return z
