import numpy as np
from scipy.ndimage import zoom

def gelu(x):
    """GELU 激活函数实现"""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))

def softmax(x, axis=-1):
    """Softmax 函数实现"""
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / e_x.sum(axis=axis, keepdims=True)

class LayerNorm:
    def __init__(self, weight, bias, eps=1e-6):
        self.weight = weight
        self.bias = bias
        self.eps = eps

    def __call__(self, x):
        mean = x.mean(-1, keepdims=True)
        var = x.var(-1, keepdims=True)
        return (x - mean) / np.sqrt(var + self.eps) * self.weight + self.bias

class Linear:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        return x @ self.weight.T + self.bias

class LayerScale:
    def __init__(self, lambda1):
        self.lambda1 = lambda1

    def __call__(self, x):
        return x * self.lambda1

class Embeddings:
    def __init__(self, weights):
        self.hidden_size = 768
        self.patch_size = 14
        self.cls_token = weights["embeddings.cls_token"]
        self.position_embeddings = weights["embeddings.position_embeddings"]
        # 将卷积权重展平为全连接层格式
        self.patch_embed_w = weights["embeddings.patch_embeddings.projection.weight"].reshape(768, -1).T
        self.patch_embed_b = weights["embeddings.patch_embeddings.projection.bias"].reshape(768, 1).T

    def pixel2patches(self, pixel_values):
        B, C, H, W = pixel_values.shape
        patches = []
        for i in range(0, H, self.patch_size):
            for j in range(0, W, self.patch_size):
                patch = pixel_values[:, :, i:i+self.patch_size, j:j+self.patch_size].reshape(B, -1)
                patches.append(patch)
        return np.stack(patches, axis=1)

    def interpolate_pos_encoding(self, embeddings, height, width):
        cls_pos = self.position_embeddings[:, :1, :]
        patch_pos = self.position_embeddings[:, 1:, :]
        
        # 原始网格 37x37
        old_gs = int(np.sqrt(patch_pos.shape[1]))
        new_gs_h, new_gs_w = height // self.patch_size, width // self.patch_size
        
        if old_gs == new_gs_h and old_gs == new_gs_w:
            return self.position_embeddings

        # 关键修改：使用 order=3 (Bicubic) 并开启 grid_wrap
        patch_pos = patch_pos.reshape(1, old_gs, old_gs, -1)
        zoom_factors = (1, new_gs_h / old_gs, new_gs_w / old_gs, 1)
        
        # 使用 scipy.ndimage.zoom 的 order=3 模拟 torch 的 bicubic
        patch_pos = zoom(patch_pos, zoom_factors, order=3) 
        
        patch_pos = patch_pos.reshape(1, -1, self.hidden_size)
        return np.concatenate([cls_pos, patch_pos], axis=1)

    def __call__(self, pixel_values):
        B, _, H, W = pixel_values.shape
        x = self.pixel2patches(pixel_values) @ self.patch_embed_w + self.patch_embed_b
        cls_token = np.tile(self.cls_token, (B, 1, 1))
        x = np.concatenate([cls_token, x], axis=1)
        return x + self.interpolate_pos_encoding(x, H, W)

class MultiHeadAttention:
    def __init__(self, config, prefix, weights):
        self.num_heads = config['num_heads']
        self.head_dim = config['hidden_size'] // self.num_heads
        self.scale = self.head_dim ** -0.5
        
        # 修正这里的权重路径拼接
        # 通常 Dinov2 的 NPZ 结构是 encoder.layer.X.attention.attention.query...
        attn_prefix = f"{prefix}.attention.attention" 
        out_prefix = f"{prefix}.attention.output"

        self.q_proj = Linear(weights[f"{attn_prefix}.query.weight"], weights[f"{attn_prefix}.query.bias"])
        self.k_proj = Linear(weights[f"{attn_prefix}.key.weight"], weights[f"{attn_prefix}.key.bias"])
        self.v_proj = Linear(weights[f"{attn_prefix}.value.weight"], weights[f"{attn_prefix}.value.bias"])
        self.out_proj = Linear(weights[f"{out_prefix}.dense.weight"], weights[f"{out_prefix}.dense.bias"])

    def __call__(self, x):
        B, N, C = x.shape
        # 生成 Q, K, V 并切分为多头格式: (Batch, Heads, Sequence, Head_Dim)
        q = self.q_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        
        # 计算 Scaled Dot-Product Attention
        attn = softmax((q @ k.transpose(0, 1, 3, 2)) * self.scale)
        
        # 合并多头并映射回原始维度
        x = (attn @ v).transpose(0, 2, 1, 3).reshape(B, N, C)
        return self.out_proj(x)

class MLP:
    def __init__(self, prefix, weights):
        self.fc1 = Linear(weights[f"{prefix}.mlp.fc1.weight"], weights[f"{prefix}.mlp.fc1.bias"])
        self.fc2 = Linear(weights[f"{prefix}.mlp.fc2.weight"], weights[f"{prefix}.mlp.fc2.bias"])

    def __call__(self, x):
        return self.fc2(gelu(self.fc1(x)))

class TransformerBlock:
    def __init__(self, config, idx, weights):
        p = f"encoder.layer.{idx}"
        self.norm1 = LayerNorm(weights[f"{p}.norm1.weight"], weights[f"{p}.norm1.bias"])
        self.attn = MultiHeadAttention(config, p, weights)
        self.ls1 = LayerScale(weights[f"{p}.layer_scale1.lambda1"])
        
        self.norm2 = LayerNorm(weights[f"{p}.norm2.weight"], weights[f"{p}.norm2.bias"])
        self.mlp = MLP(p, weights)
        self.ls2 = LayerScale(weights[f"{p}.layer_scale2.lambda1"])

    def __call__(self, x):
        # 注意力支路 + 残差连接
        x = x + self.ls1(self.attn(self.norm1(x)))
        # MLP支路 + 残差连接
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x

class Dinov2Numpy:
    def __init__(self, weights):
        self.config = {
            "hidden_size": 768,
            "num_heads": 12,
            "num_layers": 12,
            "patch_size": 14
        }
        self.embeddings = Embeddings(weights)
        self.blocks = [TransformerBlock(self.config, i, weights) for i in range(self.config["num_layers"])]
        self.norm = LayerNorm(weights["layernorm.weight"], weights["layernorm.bias"])

    def __call__(self, pixel_values):
        # 1. 图像分块与位置编码
        x = self.embeddings(pixel_values)
        # 2. 经过 12 层 Transformer Block
        for blk in self.blocks:
            x = blk(x)
        # 3. 最后归一化
        x = self.norm(x)
        # 4. 提取 CLS Token 作为图像全局特征向量
        return x[:, 0]