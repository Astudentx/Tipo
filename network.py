import torch.nn.functional as F

import torch.nn as nn
from torch.nn.init import trunc_normal_

from BaseModel.basemodel import BaseModel
from config import Config

import torch
config = Config()
class MyNet(nn.Module):
    def __init__(self):
        super(MyNet, self).__init__()
        self.param_w = nn.Parameter(torch.randn(1, 10952), requires_grad=True)
        self.param_b = nn.Parameter(torch.randn(1, 10952), requires_grad=True)
    def forward(self, x):
        # 16*10952
        x = torch.mul(x, self.param_w)
        x = torch.add(x, self.param_b)
        # wei_t500, index = torch.topk(self.param_w, 1000, largest=True, sorted=True, out=None)
        # print(wei_t500)
        # print(index)
        x = torch.relu(x)
        return x



class SENetAttention(nn.Module):
    """
    Squeeze-and-Excitation Attention
    输入shape: [batch_size, num_fields, d_embed]   #num_fields即num_features
    输出shape: [batch_size, num_fields, d_embed]
    """

    def __init__(self, num_fields, reduction_ratio=3):
        super().__init__()
        reduced_size = max(1, int(num_fields / reduction_ratio))
        self.excitation = nn.Sequential(nn.Linear(num_fields, reduced_size, bias=False),
                                        nn.ReLU(),
                                        nn.Linear(reduced_size, num_fields, bias=False),
                                        nn.ReLU())
    def forward(self, x):
        # print(x.shape)
        # Z = torch.mean(x, dim=0, out=None)  # 1,Sequeeze计算给定张量的平均值
        # print(Z.shape)
        A = self.excitation(x)  # 2,Excitation
        # print(A.shape)
        # V = x*A.unsqueeze(-1)  # 3,Re-Weight
        V = x*A  # 3,Re-Weight
        return V

class ResidualBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(ResidualBlock, self).__init__()
        self.linear1 = nn.Linear(in_features=input_dim, out_features=hidden_dim, bias=True)
        self.linear2 = nn.Linear(in_features=hidden_dim, out_features=input_dim, bias=True)

    def forward(self, x):
        out = self.linear2(torch.relu(self.linear1(x)))
        out = out + x
        out = torch.relu(out)
        return out


class Deep(nn.Module):
    def __init__(self, input_dim, deep_layers):
        super(Deep, self).__init__()

        # deep_layers.insert(0, input_dim)
        deep_ayer_list = []
        for layer in list(zip(deep_layers[:-1], deep_layers[1:])):
            deep_ayer_list.append(nn.Linear(layer[0], layer[1]))
            deep_ayer_list.append(nn.BatchNorm1d(layer[1], affine=False))
            deep_ayer_list.append(nn.ReLU(inplace=True))
        self._deep = nn.Sequential(*deep_ayer_list)

    def forward(self, x):
        out = self._deep(x)
        return out


class Cross(nn.Module):
    """
    the operation is this module is x_0 * x_l^T * w_l + x_l + b_l for each layer, and x_0 is the init input
    """

    def __init__(self, input_dim, num_cross_layers):
        super(Cross, self).__init__()

        self.num_cross_layers = num_cross_layers
        weight_w = []
        weight_b = []
        batchnorm = []
        self.para = torch.nn.Parameter(torch.ones(1).requires_grad_())
        self.para.data.fill_(0.5)
        self.x_layer = nn.Linear(10952, 10952)

        for i in range(num_cross_layers):
            weight_w.append(nn.Parameter(torch.nn.init.normal_(torch.empty(input_dim))))
            weight_b.append(nn.Parameter(torch.nn.init.normal_(torch.empty(input_dim))))
            batchnorm.append(nn.BatchNorm1d(input_dim, affine=False))

        self.weight_w = nn.ParameterList(weight_w)
        # print('weight_w', weight_w)
        self.weight_b = nn.ParameterList(weight_b)
        self.bn = nn.ModuleList(batchnorm)

    def forward(self, x):
        out = x
        x = x.reshape(x.shape[0], -1, 1)
        w_list = []
        for i in range(self.num_cross_layers):
            xxTw = torch.matmul(x, torch.matmul(torch.transpose(out.reshape(out.shape[0], -1, 1), 1, 2),
                                                self.weight_w[i].reshape(1, -1, 1)))
            xxTw = xxTw.reshape(xxTw.shape[0], -1)
            # out = self.x_layer(out)
            out = torch.mul(out, self.para)
            out = xxTw + self.weight_b[i] + out
            out = self.bn[i](out)
            w_list.append(self.weight_b[i].detach().cpu().numpy())
        # np.save('output/w_list.npy', np.array(w_list))
        return out


class AgentAttention(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_agents):
        super(AgentAttention, self).__init__()
        self.num_agents = num_agents
        self.attention_fc = nn.Linear(input_dim, hidden_dim)
        self.context_fc = nn.Linear(hidden_dim, output_dim)
        self.softmax = nn.Softmax(dim=1)  # Attention over agents

    def forward(self, x):
        x = x.view(x.size(0), self.num_agents, -1)
        batch_size, num_agents, input_dim = x.size()
        # Compute attention scores
        attention_scores = self.attention_fc(x)  # Shape: (batch_size, num_agents, hidden_dim)
        attention_scores = torch.tanh(attention_scores)  # Non-linearity
        attention_weights = self.softmax(attention_scores)  # Shape: (batch_size, num_agents, hidden_dim)
        # Compute context vector
        context_vector = torch.einsum('bij,bik->bjk', attention_weights,
                                      x)  # Shape: (batch_size, hidden_dim, input_dim)
        context_vector = context_vector.sum(dim=1)  # Shape: (batch_size, input_dim)
        # Compute final output
        output = self.context_fc(context_vector)  # Shape: (batch_size, output_dim)
        output = output.unsqueeze(1).repeat(1, num_agents, 1)  # Shape: (batch_size, num_agents, output_dim)
        return output






class AgentAttention5(nn.Module):
    def __init__(self, dim, num_patches, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.,
                 sr_ratio=1, agent_num=49, **kwargs):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divisible by num_heads {num_heads}."

        self.dim = dim
        self.num_patches = num_patches
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv1d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

        self.agent_num = agent_num
        self.dwc = nn.Conv1d(in_channels=dim, out_channels=dim, kernel_size=3, padding=1, groups=dim)
        self.an_bias = nn.Parameter(torch.zeros(num_heads, agent_num))
        self.na_bias = nn.Parameter(torch.zeros(num_heads, agent_num))
        self.ah_bias = nn.Parameter(torch.zeros(1, num_heads, agent_num))
        self.aw_bias = nn.Parameter(torch.zeros(1, num_heads, agent_num))
        self.ha_bias = nn.Parameter(torch.zeros(1, num_heads, agent_num))
        self.wa_bias = nn.Parameter(torch.zeros(1, num_heads, agent_num))
        trunc_normal_(self.an_bias, std=.02)
        trunc_normal_(self.na_bias, std=.02)
        trunc_normal_(self.ah_bias, std=.02)
        trunc_normal_(self.aw_bias, std=.02)
        trunc_normal_(self.ha_bias, std=.02)
        trunc_normal_(self.wa_bias, std=.02)
        self.pool = nn.AdaptiveAvgPool1d(output_size=agent_num)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        b, n, c = x.shape
        num_heads = self.num_heads
        head_dim = c // num_heads
        q = self.q(x)

        if self.sr_ratio > 1:
            x_ = x.permute(0, 2, 1)  # (b, c, n)
            x_ = self.sr(x_)  # (b, c, n//sr_ratio)
            x_ = self.norm(x_.permute(0, 2, 1))  # (b, n//sr_ratio, c)
            kv = self.kv(x_).reshape(b, -1, 2, c).permute(2, 0, 1, 3)  # (2, b, n//sr_ratio, c)
        else:
            kv = self.kv(x).reshape(b, -1, 2, c).permute(2, 0, 1, 3)  # (2, b, n, c)
        k, v = kv[0], kv[1]

        agent_tokens = self.pool(q.permute(0, 2, 1)).permute(0, 2, 1)  # (b, agent_num, c)
        q = q.reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)  # (b, num_heads, n, head_dim)
        k = k.reshape(b, k.shape[1], num_heads, head_dim).permute(0, 2, 1, 3)  # (b, num_heads, n/sr_ratio, head_dim)
        v = v.reshape(b, v.shape[1], num_heads, head_dim).permute(0, 2, 1, 3)  # (b, num_heads, n/sr_ratio, head_dim)
        agent_tokens = agent_tokens.reshape(b, self.agent_num, num_heads, head_dim).permute(0, 2, 1, 3)  # (b, num_heads, agent_num, head_dim)

        position_bias1 = nn.functional.interpolate(self.an_bias.unsqueeze(-1), size=(n,), mode='linear').squeeze(-1)  # (num_heads, agent_num, n)
        position_bias1 = position_bias1.unsqueeze(0).repeat(b, 1, 1, 1)  # (b, num_heads, agent_num, n)
        position_bias2 = (self.ah_bias + self.aw_bias).reshape(1, num_heads, self.agent_num, 1).repeat(b, 1, 1, n)  # (b, num_heads, agent_num, n)
        position_bias = position_bias1 + position_bias2  # (b, num_heads, agent_num, n)
        agent_attn = self.softmax((agent_tokens * self.scale) @ k.transpose(-2, -1) + position_bias)  # (b, num_heads, agent_num, n)
        agent_attn = self.attn_drop(agent_attn)
        agent_v = agent_attn @ v  # (b, num_heads, agent_num, head_dim)

        agent_bias1 = nn.functional.interpolate(self.na_bias.unsqueeze(-1), size=(n,), mode='linear').squeeze(-1)  # (num_heads, agent_num, n)
        agent_bias1 = agent_bias1.unsqueeze(0).permute(0, 1, 3, 2).repeat(b, 1, 1, 1)  # (b, num_heads, n, agent_num)
        agent_bias2 = (self.ha_bias + self.wa_bias).reshape(1, num_heads, 1, self.agent_num).repeat(b, 1, n, 1)  # (b, num_heads, n, agent_num)
        agent_bias = agent_bias1 + agent_bias2  # (b, num_heads, n, agent_num)
        q_attn = self.softmax((q * self.scale) @ agent_tokens.transpose(-2, -1) + agent_bias)  # (b, num_heads, n, agent_num)
        q_attn = self.attn_drop(q_attn)
        x = q_attn @ agent_v  # (b, num_heads, n, head_dim)

        x = x.transpose(1, 2).reshape(b, n, c)  # (b, n, c)
        v = v.permute(0, 2, 1, 3).reshape(b, c, v.shape[2])  # (b, c, n/sr_ratio)
        x = x + self.dwc(v).permute(0, 2, 1).reshape(b, n, c)  # (b, n, c)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x





class DCiPatho(BaseModel):
    def __init__(self):
        super(DCiPatho, self).__init__(config)
        self._input_dim = config.freqs_nums
        self.demd = config.demd_s
        self._field = config.field

        self.out_layer1 = nn.Linear(self._input_dim, config.out_layer_dims)
        self.out_layer2 = nn.Linear(config.deep_layers[-1], config.out_layer_dims)
        self.drop_layer = nn.Dropout(p=config.Dropout)
        self.residual_layers = nn.ModuleList([
            # 根据稀疏特征的个数创建对应个数的Embedding层，Embedding输入大小是稀疏特征的类别总数，输出稠密向量的维度由config文件配置
            ResidualBlock(self._input_dim, layer) for layer in config.hidden_layers
        ])
        #self._MyNet = MyNet()
        # self._SENet = SENetAttention(self._input_dim)
        self._SENet = SENetAttention(10952)
        # self.agent_attention = AgentAttention(96,96,96,32)
#        self.tran_en = TransformerEncoderModel(3072,32,4,32,1,96)
        self.agent_attention5 = AgentAttention5(48,64,8,qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0, sr_ratio=1, agent_num=49)
        self._deepNet = Deep(self._input_dim, config.deep_layers)
        self._crossNet = Cross(self._input_dim, config.num_cross_layers)
        self._final_dim = 3 * config.out_layer_dims
        self.end_layer1 = nn.Linear(self._final_dim, config.end_dims[-3])
        self.end_layer2 = nn.Linear(config.end_dims[-3], config.end_dims[-1])
        self._final_linear = nn.Linear(config.end_dims[-1], 4)


    def forward(self, x):
        input = x  # 16*10952

        #first = x
        # input = self._MyNet(input)
        input = self._SENet(input)
        #print("1")
        #second = input
        #避免梯度消失，网络越深，效果不会变差
        for residual in self.residual_layers:
            input = residual(input)
        res_out = torch.relu(self.out_layer1(input))
        #print("2")
        deep_out = self._deepNet(x)
        deep_out = torch.relu(self.out_layer2(deep_out))
        #print("3")
        cross_out = self._crossNet(x)
        cross_out = torch.relu(self.out_layer1(cross_out))
        # final_input = torch.cat([res_out, cross_out], dim=1)
        final_input = torch.cat([res_out, deep_out, cross_out], dim=1)#B*3072
       # thrid = final_input
        # final_input = self.performer_attention(final_input)
        #final_input = self._selfatten(final_input)
        #final_input = self._multi(final_input)
        ########----SENet-----#######
 #       final_input = self._SENet(final_input)
        #final_input = self.agent_attention(final_input)
        #final_input = self.agent_attention1(final_input.reshape(final_input.shape[0], 64, 48),int(64**0.5),int(64**0.5))
        final_input = self.agent_attention5(final_input.reshape(final_input.shape[0], 64, 48))
       # final_input = self.agent_attention5(final_input.reshape(final_input.shape[0], 64, 48))
       # final_input = self.agent_attention5(final_input.reshape(final_input.shape[0], 64, 48))
# end2 = self.tran_en(final_input)
        # final_input = self.drop_layer(final_input)
        final_input = self.drop_layer(final_input.view(x.size(0),-1))
        #four = final_input

        # final_input = self.endl(final_input)
        end1 = self.end_layer1(final_input)
        end2 = self.end_layer2(end1)
        output = self._final_linear(end2)

       # return output,first,second,thrid,four
        return output
