import math
import numpy as np


class LayerNorm:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        """Provided: Normalize each token's features; input/output [B,L,D]."""
        # Step 1: Average the last axis and retain it for broadcasting; [B,L,1].
        mean = x.mean(axis=-1, keepdims=True)

        # Step 2: Subtract the mean from each feature; [B,L,D].
        centered = x - mean

        # Step 3: Average squared deviations to obtain the variance; [B,L,1].
        variance = (centered * centered).mean(axis=-1, keepdims=True)

        # Step 4: Divide by sqrt(variance + 1e-5) to avoid division by zero.
        normalized = centered / np.sqrt(variance + 1e-5)

        # Step 5: Apply the learned scale and bias by broadcasting; [B,L,D].
        return normalized * self.weight + self.bias


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight'] # [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads                  # 64

    def split_heads(self, x):
        """TODO-02: Split D features into H heads; D=768,H=12 or D=512,H=8.

        Input : [B, L, D] token features (D = H * head_dim).
        Output: [B, H, L, head_dim] so every head can attend independently.
        """
        # Step 1: Separate head and feature axes; [B,L,D] -> [B,L,H,64]. [TODO-02]
        # The last D=768 (or 512) features are simply H consecutive blocks of 64,
        # so a plain reshape splits them into (heads, head_dim) without mixing.
        batch, length, width = x.shape
        x = x.reshape(batch, length, self.heads, self.head_dim)

        # Step 2: Move the head axis before tokens; [B,L,H,64] -> [B,H,L,64]. [TODO-02]
        # With heads as the leading axis, the following matrix products run one
        # independent L x L attention per head in a single batched operation.
        return x.transpose(0, 2, 1, 3)

    def __call__(self, x, causal=False):
        """TODO-03: Compute H-head attention; input/output [B,L,D]."""
        # Step 1: Apply the combined linear projection; [B,L,D] -> [B,L,3D]. [TODO-03]
        # Original OpenCLIP linear weights are [out,in], so use weight.T.
        # One matmul produces Q, K and V together; their bias is added here.
        projected = x @ self.qkv_weight.T + self.qkv_bias

        # Step 2: Slice the last axis into three D-feature arrays Q, K and V. [TODO-03]
        # np.split cuts [B,L,3D] into three contiguous [B,L,D] blocks: Q | K | V.
        q, k, v = np.split(projected, 3, axis=-1)

        # Step 3: Split each array into H heads; [B,L,D] -> [B,H,L,64]. (provided)
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # Step 4: Transpose K's last two axes; [B,H,L,64] -> [B,H,64,L]. [TODO-03]
        # Swapping only the last two axes keeps batch and head axes in place.
        k = k.transpose(0, 1, 3, 2)

        # Step 5: Multiply Q by K-transposed and divide by sqrt(64); [B,H,L,L]. [TODO-03]
        # Entry (i, j) is the raw dot product q_i . k_j / 8 for head h.
        scores = q @ k / math.sqrt(self.head_dim)

        # Step 6: This OpenCLIP checkpoint has no text padding-key mask. (provided)
        # Causal attention prevents future PAD tokens from affecting the EOT token.

        # Step 7: For causal text attention, hide keys after each query position. (provided)
        # A query at position i can only see keys 0 through i.
        if causal:
            for query in range(x.shape[1]):
                scores[:, :, query, query + 1:] = -1e9

        # Step 8: Subtract each row's maximum before exponentiating; [B,H,L,1]. [TODO-03]
        # Softmax is shift-invariant; removing the row max prevents exp overflow
        # and turns the masked -1e9 entries into exact zeros after Step 9.
        row_max = scores.max(axis=-1, keepdims=True)
        shifted = scores - row_max

        # Step 9: Exponentiate the shifted scores; [B,H,L,L]. [TODO-03]
        exponentials = np.exp(shifted)

        # Step 10: Divide by each row's sum to obtain attention probabilities. [TODO-03]
        # Every row (one query) now sums to 1 over the keys it is allowed to see.
        probabilities = exponentials / exponentials.sum(axis=-1, keepdims=True)

        # Step 11: Weight the values by these probabilities; [B,H,L,64]. [TODO-03]
        # Each query position receives a convex combination of the value vectors.
        context = probabilities @ v

        # Step 12: Move tokens before heads; [B,H,L,64] -> [B,L,H,64]. [TODO-03]
        context = context.transpose(0, 2, 1, 3)

        # Step 13: Join H heads back into D features; [B,L,H,64] -> [B,L,D]. [TODO-03]
        # Row-major reshape is the exact inverse of split_heads' reshape.
        context = context.reshape(x.shape[0], x.shape[1], self.width)

        # Step 14: Apply the output linear projection; [B,L,D]. [TODO-03]
        # Mixes information across heads and adds the learned output bias.
        return context @ self.out_weight.T + self.out_bias

class GELU:
    def __call__(self, x):
        """Provided: Exact OpenCLIP GELU using basic loops and standard-library erf."""
        # Step 1: Flatten the array to visit scalar values with a plain Python loop.
        values = x.reshape(-1)
        activated = []

        # Step 2: Evaluate erf(x/sqrt(2)); math.erf is a Python standard-library function.
        divisor = math.sqrt(2.0)
        for value in values:
            activated.append(math.erf(float(value) / divisor))

        # Step 3: Restore the original shape and float32 dtype.
        erf_values = np.array(activated, dtype='float32').reshape(x.shape)

        # Step 4: Apply GELU(x)=0.5*x*(1+erf(x/sqrt(2))), matching the actual weights.
        return 0.5 * x * (1.0 + erf_values)


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'],weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'],weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights,prefix+'.attn',heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']  # [4D,D]
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']  # [D,4D]
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        """TODO-04: Connect attention, MLP and residual paths; [B,L,D]."""
        # Pre-LN Transformer block: x = x + Attn(LN1(x)); x = x + MLP(LN2(x)).
        # Step 1: Normalize features before attention; [B,L,D]. [TODO-04]
        normalized = self.norm1(x)

        # Step 2: Run attention with the supplied causal settings. [TODO-04]
        # causal=False (image) lets all tokens see each other; True (text) forbids looking ahead.
        attention = self.attention(normalized, causal=causal)

        # Step 3: Add the attention output to the original input (first residual). [TODO-04]
        # The un-normalized x is carried around the sub-layer unchanged.
        x = x + attention

        # Step 4: Normalize again before the MLP; [B,L,D]. [TODO-04]
        normalized = self.norm2(x)

        # Step 5: Apply the first linear layer; [B,L,D] -> [B,L,4D]. [TODO-04]
        # fc1 weight is [4D,D] = [out,in], hence the transpose.
        hidden = normalized @ self.fc1_weight.T + self.fc1_bias

        # Step 6: Apply GELU to the 4D hidden features. [TODO-04]
        hidden = self.gelu(hidden)

        # Step 7: Apply the second linear layer; [B,L,4D] -> [B,L,D]. [TODO-04]
        # fc2 weight is [D,4D] = [out,in], bringing features back to width D.
        mlp = hidden @ self.fc2_weight.T + self.fc2_bias

        # Step 8: Add the MLP output to x (second residual); [B,L,D]. [TODO-04]
        return x + mlp

class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072) # [768,3072]
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']             # [50,768]
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = []
        for layer in range(12):
            prefix = 'visual.transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 12))
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']                           # [768,512]

    def patchify(self, images):
        """TODO-01: Split [B,3,224,224] into forty-nine 32x32 patches; [B,49,3072].

        The result mimics a Conv2d(3->768, kernel=32, stride=32) input layout:
        49 patches in row-major grid order, each flattened as (C, 32, 32).
        """
        # Step 1: Separate patch-grid axes from pixels; [B,3,7,32,7,32]. [TODO-01]
        # 224 = 7 * 32, so y -> (patch_row, pixel_row) and x -> (patch_col, pixel_col).
        batch = images.shape[0]
        patches = images.reshape(batch, 3, 7, 32, 7, 32)

        # Step 2: Put patch rows/columns before patch pixels; [B,7,7,3,32,32]. [TODO-01]
        # Axes: (B | grid_h, grid_w | channel, inner_h, inner_w). A view, no data copy.
        patches = patches.transpose(0, 2, 4, 1, 3, 5)

        # Step 3: Flatten in row-major patch order; 49 patches, 3*32*32=3072 pixels. [TODO-01]
        # Patch order = top-left to bottom-right; inside each patch: C then H then W,
        # which matches how visual.conv1.weight [768,3,32,32] is flattened.
        return patches.reshape(batch, 49, 3072)

    def embed(self, images):
        """TODO-05: Build visual tokens and add learned positions; [B,50,768]."""
        # Step 1: Turn the pixels into forty-nine patch vectors; [B,49,3072]. (provided)
        patches = self.patchify(images)

        # Step 2: Project each patch to 768 features; [B,49,768]. [TODO-05]
        # The original patch convolution has no bias and uses [out,in] weights.
        # With kernel = stride = 32 that convolution is exactly this linear map.
        patches = patches @ self.patch_weight.T

        # Step 3: Repeat the CLS token for every image; [1,1,768] -> [B,1,768]. (provided)
        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        # Step 4: Prepend CLS to the patch sequence; [B,50,768]. [TODO-05]
        # CLS becomes token 0, the 49 patches shift to positions 1..49.
        x = np.concatenate([cls, patches], axis=1)

        # Step 5: Add the learned position vectors by broadcasting; [B,50,768]. [TODO-05]
        # position is [50,768] and is broadcast over the batch axis.
        return x + self.position

    def __call__(self, images):
        """TODO-06: Return unit-length image vectors; [B,512]."""
        # Step 1: Build patch/CLS embeddings; [B,50,768]. (provided)
        x = self.embed(images)

        # Step 2: Normalize the visual tokens before the Transformer. [TODO-06]
        x = self.pre_norm(x)

        # Step 3: Run all 12 Transformer layers with all image tokens visible. [TODO-06]
        # causal=False: image attention is bidirectional over CLS + 49 patches.
        for block in self.blocks:
            x = block(x, causal=False)

        # Step 4: Select CLS at token zero; [B,50,768] -> [B,768]. [TODO-06]
        # CLS has gathered information from every patch through the 12 layers.
        x = x[:, 0]

        # Step 5: Normalize CLS, then project into the shared space; [B,512]. [TODO-06]
        # visual.proj is already [in,out], so do NOT transpose it.
        output = self.post_norm(x) @ self.projection

        # Step 6: Sum squared features, then take sqrt for row lengths; [B,1]. [TODO-06]
        # L2 norm per row; keepdims leaves [B,1] so it broadcasts against [B,512].
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))

        # Step 7: Clamp lengths below 1e-12 with boolean indexing. [TODO-06]
        # Guards the division against a zero vector without branching.
        lengths[lengths < 1e-12] = 1e-12

        # Step 8: Divide each vector by its length using broadcasting; [B,512]. [TODO-06]
        # Unit vectors make a dot product equal to cosine similarity.
        return output / lengths

