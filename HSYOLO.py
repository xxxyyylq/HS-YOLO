import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.block import Bottleneck, C3k2, DFL
from ultralytics.nn.modules.conv import Conv, autopad
from ultralytics.utils.tal import dist2bbox, make_anchors


__all__ = [
    "SSGLI",
    "CGSI",
    "CSAC3k2",
    "SDEDHead",
]


# ============================================================
# SS-GLI: State-Space Guided Global-Local Integration Block
# ============================================================

class LayerNorm1D(nn.Module):
    def __init__(self, num_channels, eps=1e-5, affine=True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight + self.bias if self.affine else x


class ConvLayer2D(nn.Module):
    def __init__(
        self,
        c1,
        c2,
        k=3,
        s=1,
        p=0,
        d=1,
        g=1,
        norm=nn.BatchNorm2d,
        act=nn.ReLU,
        bn_weight_init=1,
    ):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, p, dilation=d, groups=g, bias=False)
        self.norm = norm(c2) if norm else None
        self.act = act() if act else None

        if self.norm:
            nn.init.constant_(self.norm.weight, bn_weight_init)
            nn.init.constant_(self.norm.bias, 0)

    def forward(self, x):
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x


class ConvLayer1D(nn.Module):
    def __init__(
        self,
        c1,
        c2,
        k=3,
        s=1,
        p=0,
        d=1,
        g=1,
        norm=nn.BatchNorm1d,
        act=nn.ReLU,
        bn_weight_init=1,
    ):
        super().__init__()
        self.conv = nn.Conv1d(c1, c2, k, s, p, dilation=d, groups=g, bias=False)
        self.norm = norm(c2) if norm else None
        self.act = act() if act else None

        if self.norm:
            nn.init.constant_(self.norm.weight, bn_weight_init)
            nn.init.constant_(self.norm.bias, 0)

    def forward(self, x):
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x


class FFN(nn.Module):
    def __init__(self, c, hidden_c):
        super().__init__()
        self.fc1 = ConvLayer2D(c, hidden_c, k=1)
        self.fc2 = ConvLayer2D(hidden_c, c, k=1, act=None, bn_weight_init=0)

    def forward(self, x):
        return self.fc2(self.fc1(x))


class HSMSSD(nn.Module):
    def __init__(self, d_model, ssd_expand=1, A_init_range=(1, 16), state_dim=64):
        super().__init__()
        self.d_inner = int(ssd_expand * d_model)
        self.state_dim = state_dim

        self.BCdt_proj = ConvLayer1D(d_model, 3 * state_dim, k=1, norm=None, act=None)
        self.dw = ConvLayer2D(
            3 * state_dim,
            3 * state_dim,
            k=3,
            p=1,
            g=3 * state_dim,
            norm=None,
            act=None,
            bn_weight_init=0,
        )
        self.hz_proj = ConvLayer1D(d_model, 2 * self.d_inner, k=1, norm=None, act=None)
        self.out_proj = ConvLayer1D(
            self.d_inner,
            d_model,
            k=1,
            norm=None,
            act=None,
            bn_weight_init=0,
        )

        self.A = nn.Parameter(torch.empty(state_dim, dtype=torch.float32).uniform_(*A_init_range))
        self.D = nn.Parameter(torch.ones(1))
        self.D._no_weight_decay = True
        self.act = nn.SiLU(inplace=False)

    def forward(self, x, size):
        b, _, _ = x.shape
        h, w = size

        BCdt = self.BCdt_proj(x)
        BCdt = self.dw(BCdt.view(b, -1, h, w)).flatten(2)
        B, C, dt = torch.split(
            BCdt,
            [self.state_dim, self.state_dim, self.state_dim],
            dim=1,
        )

        A = (dt.contiguous() + self.A.view(1, -1, 1)).softmax(-1)
        h_state = x @ (A * B.contiguous()).transpose(-2, -1)

        h_state, z = torch.split(
            self.hz_proj(h_state),
            [self.d_inner, self.d_inner],
            dim=1,
        )
        h_state = self.out_proj(
            h_state.contiguous() * self.act(z.clone()) + h_state.contiguous() * self.D
        )

        y = h_state @ C.contiguous()
        return y.view(b, -1, h, w).contiguous(), h_state


class SSGLIUnit(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, ssd_expand=1, state_dim=64):
        super().__init__()
        self.dwconv1 = ConvLayer2D(
            dim,
            dim,
            k=3,
            p=1,
            g=dim,
            bn_weight_init=0,
            act=None,
        )
        self.norm = LayerNorm1D(dim)
        self.mixer = HSMSSD(dim, ssd_expand=ssd_expand, state_dim=state_dim)
        self.dwconv2 = ConvLayer2D(
            dim,
            dim,
            k=3,
            p=1,
            g=dim,
            bn_weight_init=0,
            act=None,
        )
        self.ffn = FFN(dim, int(dim * mlp_ratio))
        self.alpha = nn.Parameter(1e-4 * torch.ones(4, dim), requires_grad=True)

    def forward(self, x):
        alpha = torch.sigmoid(self.alpha).view(4, -1, 1, 1)

        x = (1 - alpha[0]) * x + alpha[0] * self.dwconv1(x)

        x_prev = x
        _, _, h, w = x.shape
        x, _ = self.mixer(self.norm(x.flatten(2)), (h, w))
        x = (1 - alpha[1]) * x_prev + alpha[1] * x

        x = (1 - alpha[2]) * x + alpha[2] * self.dwconv2(x)
        x = (1 - alpha[3]) * x + alpha[3] * self.ffn(x)
        return x


class SSGLI(C3k2):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        self.m = nn.ModuleList(SSGLIUnit(self.c) for _ in range(n))


# ============================================================
# CGSI: Conditional-Gated Scale Interaction
# ============================================================

class CAA_HSFPN(nn.Module):
    def __init__(self, ch, flag=True, h_kernel_size=11, v_kernel_size=11):
        super().__init__()
        self.flag = flag
        self.avg_pool = nn.AvgPool2d(7, 1, 3)
        self.conv1 = Conv(ch, ch)
        self.h_conv = nn.Conv2d(
            ch,
            ch,
            (1, h_kernel_size),
            1,
            (0, h_kernel_size // 2),
            groups=ch,
        )
        self.v_conv = nn.Conv2d(
            ch,
            ch,
            (v_kernel_size, 1),
            1,
            (v_kernel_size // 2, 0),
            groups=ch,
        )
        self.conv2 = Conv(ch, ch)
        self.act = nn.Sigmoid()

    def forward(self, x):
        attn = self.avg_pool(x)
        attn = self.conv1(attn)
        attn = self.h_conv(attn)
        attn = self.v_conv(attn)
        attn = self.act(self.conv2(attn))
        return attn * x if self.flag else attn


class RepConv(nn.Module):
    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=3, s=1, p=1, g=1, act=True, bn=False):
        super().__init__()
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
        self.bn = nn.BatchNorm2d(c1) if bn and c2 == c1 and s == 1 else None
        self.conv1 = Conv(c1, c2, k, s, p=p, g=g, act=False)
        self.conv2 = Conv(c1, c2, 1, s, p=(p - k // 2), g=g, act=False)

    def forward(self, x):
        identity = 0 if self.bn is None else self.bn(x)
        return self.act(self.conv1(x) + self.conv2(x) + identity)


class CGSI(nn.Module):
    def __init__(self, inc, input_dim=64):
        super().__init__()
        hidden_dim = input_dim // 2

        self.fc1 = nn.Conv2d(inc[1], hidden_dim, 1, bias=False)
        self.fc2 = nn.Conv2d(inc[0], hidden_dim, 1, bias=False)
        self.attn_L = CAA_HSFPN(hidden_dim)
        self.attn_H = CAA_HSFPN(hidden_dim)
        self.gamma_L = nn.Parameter(torch.ones(1) * 1e-4)
        self.gamma_H = nn.Parameter(torch.ones(1) * 1e-4)
        self.d_in1 = RepConv(hidden_dim, hidden_dim, k=3)
        self.d_in2 = RepConv(hidden_dim, hidden_dim, k=3)
        self.conv = Conv(input_dim, input_dim, k=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        H_feature, L_feature = x

        L_feature = self.fc1(L_feature)
        H_feature = self.fc2(H_feature)

        L_feature = L_feature + self.gamma_L * self.attn_L(L_feature)
        H_feature = H_feature + self.gamma_H * self.attn_H(H_feature)

        g_L = self.sigmoid(L_feature)
        g_H = self.sigmoid(H_feature)

        L_refined = self.d_in1(L_feature)
        H_refined = self.d_in2(H_feature)

        L_out = (
            L_refined
            + L_refined * g_L
            + (1 - g_L)
            * F.interpolate(
                g_H * H_refined,
                size=L_refined.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
        )

        H_out = (
            H_refined
            + H_refined * g_H
            + (1 - g_H)
            * F.interpolate(
                g_L * L_refined,
                size=H_refined.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
        )

        H_out = F.interpolate(
            H_out,
            size=L_out.shape[2:],
            mode="bilinear",
            align_corners=False,
        )

        return self.conv(torch.cat([H_out, L_out], dim=1))


# ============================================================
# CSA-C3k2: Cross-Scale Spatial Aggregation C3k2
# ============================================================

class CSA(nn.Module):
    def __init__(self, c1, kernel_size=7):
        super().__init__()
        self.sam_conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid(),
        )

        hidden_c = max(8, c1 // 32)
        self.conv1 = nn.Conv2d(c1, hidden_c, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_c)
        self.act = nn.Hardswish()
        self.conv_h = nn.Conv2d(hidden_c, c1, 1, bias=False)
        self.conv_w = nn.Conv2d(hidden_c, c1, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        _, _, h, w = x.shape

        x_max, _ = torch.max(x, dim=1, keepdim=True)
        x_avg = torch.mean(x, dim=1, keepdim=True)
        x_s = x * self.sam_conv(torch.cat([x_max, x_avg], dim=1))

        x_h = F.max_pool2d(x_s, (1, w))
        x_w = F.max_pool2d(x_s, (h, 1)).permute(0, 1, 3, 2)

        x_coord = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        x_h, x_w = torch.split(x_coord, [h, w], dim=2)

        out_h = self.sigmoid(self.conv_h(x_h))
        out_w = self.sigmoid(self.conv_w(x_w.permute(0, 1, 3, 2)))
        return x_s * out_h * out_w


class CSABottleneck(Bottleneck):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__(c1, c2, shortcut, g, k, e)
        self.csa = CSA(c2)

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return self.csa(y + x if self.add else y)


class CSAC3k2(C3k2):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(int(c1), int(c2), n, c3k, e, g, shortcut)
        c_ = int(c2 * e)

        if not c3k:
            self.m = nn.ModuleList(
                CSABottleneck(c_, c_, shortcut, g, k=(3, 3), e=1.0)
                for _ in range(n)
            )


# ============================================================
# SDED-Head: Shared Detail-Enhanced Decoupled Head
# ============================================================

class Conv2d_cd(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        dilation=1,
        groups=1,
        bias=False,
        theta=1.0,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
        )
        self.theta = theta

    def get_weight(self):
        w = self.conv.weight
        w_shape = w.shape
        w_flat = w.flatten(2)
        w_cd = torch.zeros_like(w_flat)
        w_cd[:, :, :] = w_flat
        w_cd[:, :, 4] = w_flat[:, :, 4] - w_flat[:, :, :].sum(dim=2)
        return w_cd.view(w_shape), self.conv.bias


class Conv2d_ad(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        dilation=1,
        groups=1,
        bias=False,
        theta=1.0,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
        )
        self.theta = theta

    def get_weight(self):
        w = self.conv.weight
        w_shape = w.shape
        w_flat = w.flatten(2)
        index = [3, 0, 1, 6, 4, 2, 7, 8, 5]
        w_ad = w_flat - self.theta * w_flat[:, :, index]
        return w_ad.view(w_shape), self.conv.bias


class Conv2d_hd(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        dilation=1,
        groups=1,
        bias=False,
        theta=1.0,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
        )

    def get_weight(self):
        w = self.conv.weight
        w_shape = w.shape
        w_hd = torch.zeros(
            w_shape[0],
            w_shape[1],
            9,
            device=w.device,
            dtype=w.dtype,
        )
        w_hd[:, :, [0, 3, 6]] = w
        w_hd[:, :, [2, 5, 8]] = -w
        return w_hd.view(w_shape[0], w_shape[1], 3, 3), self.conv.bias


class Conv2d_vd(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        dilation=1,
        groups=1,
        bias=False,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
        )

    def get_weight(self):
        w = self.conv.weight
        w_shape = w.shape
        w_vd = torch.zeros(
            w_shape[0],
            w_shape[1],
            9,
            device=w.device,
            dtype=w.dtype,
        )
        w_vd[:, :, [0, 1, 2]] = w
        w_vd[:, :, [6, 7, 8]] = -w
        return w_vd.view(w_shape[0], w_shape[1], 3, 3), self.conv.bias


class DEConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1_1 = Conv2d_cd(dim, dim, 3, bias=True)
        self.conv1_2 = Conv2d_hd(dim, dim, 3, bias=True)
        self.conv1_3 = Conv2d_vd(dim, dim, 3, bias=True)
        self.conv1_4 = Conv2d_ad(dim, dim, 3, bias=True)
        self.conv1_5 = nn.Conv2d(dim, dim, 3, padding=1, bias=True)

        self.bn = nn.BatchNorm2d(dim)
        self.act = Conv.default_act

    def forward(self, x):
        if hasattr(self, "conv1_1"):
            w1, b1 = self.conv1_1.get_weight()
            w2, b2 = self.conv1_2.get_weight()
            w3, b3 = self.conv1_3.get_weight()
            w4, b4 = self.conv1_4.get_weight()
            w5, b5 = self.conv1_5.weight, self.conv1_5.bias

            w = w1 + w2 + w3 + w4 + w5
            b = b1 + b2 + b3 + b4 + b5
            x = F.conv2d(x, w, b, stride=1, padding=1, groups=1)
        else:
            x = self.conv1_5(x)

        if hasattr(self, "bn"):
            x = self.bn(x)

        return self.act(x)

    def switch_to_deploy(self):
        w1, b1 = self.conv1_1.get_weight()
        w2, b2 = self.conv1_2.get_weight()
        w3, b3 = self.conv1_3.get_weight()
        w4, b4 = self.conv1_4.get_weight()
        w5, b5 = self.conv1_5.weight, self.conv1_5.bias

        self.conv1_5.weight = nn.Parameter(w1 + w2 + w3 + w4 + w5)
        self.conv1_5.bias = nn.Parameter(b1 + b2 + b3 + b4 + b5)

        del self.conv1_1
        del self.conv1_2
        del self.conv1_3
        del self.conv1_4


class DEConvGN(DEConv):
    def __init__(self, dim):
        super().__init__(dim)
        self.bn = nn.GroupNorm(16, dim)


class Scale(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale, dtype=torch.float))

    def forward(self, x):
        return x * self.scale


class ConvGN(nn.Module):
    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(
            c1,
            c2,
            k,
            s,
            autopad(k, p, d),
            groups=g,
            dilation=d,
            bias=False,
        )
        self.gn = nn.GroupNorm(16, c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.gn(self.conv(x)))


class SDEDHead(nn.Module):
    dynamic = False
    export = False
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)

    def __init__(self, nc=80, hidc=256, ch=()):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 16
        self.no = nc + self.reg_max * 4
        self.stride = torch.zeros(self.nl)

        self.conv = nn.ModuleList(nn.Sequential(ConvGN(c, hidc, 1)) for c in ch)
        self.share_conv = nn.Sequential(DEConvGN(hidc), DEConvGN(hidc))
        self.cv2 = nn.Conv2d(hidc, 4 * self.reg_max, 1)
        self.cv3 = nn.Conv2d(hidc, self.nc, 1)
        self.scale = nn.ModuleList(Scale(1.0) for _ in ch)
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def forward(self, x):
        for i in range(self.nl):
            x[i] = self.conv[i](x[i])
            x[i] = self.share_conv(x[i])
            x[i] = torch.cat(
                (
                    self.scale[i](self.cv2(x[i])),
                    self.cv3(x[i]),
                ),
                dim=1,
            )

        if self.training:
            return x

        shape = x[0].shape
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], dim=2)

        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (
                v.transpose(0, 1) for v in make_anchors(x, self.stride, 0.5)
            )
            self.shape = shape

        box, cls = x_cat.split((self.reg_max * 4, self.nc), dim=1)
        dbox = self.decode_bboxes(box)
        y = torch.cat((dbox, cls.sigmoid()), dim=1)

        return y if self.export else (y, x)

    def bias_init(self):
        self.cv2.bias.data[:] = 1.0
        self.cv3.bias.data[: self.nc] = math.log(5 / self.nc / (640 / 16) ** 2)

    def decode_bboxes(self, bboxes):
        return dist2bbox(
            self.dfl(bboxes),
            self.anchors.unsqueeze(0),
            xywh=True,
            dim=1,
        ) * self.strides


# YAML aliases
globals()["SS-GLI"] = SSGLI
globals()["CSA-C3k2"] = CSAC3k2
globals()["SDED-Head"] = SDEDHead
