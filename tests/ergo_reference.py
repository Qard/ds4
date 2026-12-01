"""Generate tiny independent block oracles with the official Ergo implementation.

uv run --with torch --with 'transformers @ git+https://github.com/huggingface/transformers.git@626e62ef889c9b77c4d1425e076b17ee098ae925' tests/ergo_reference.py
No checkpoint or remote code is loaded. All fixtures use FP32 branch arithmetic;
BF16/MXFP4 checkpoint parity is a separate validation gate.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace
import torch
import transformers
from transformers import ErgoConfig
from transformers.models.ergo.modeling_ergo import ErgoDecoderLayer, ErgoRotaryEmbedding, ErgoRMSNorm, apply_rotary_pos_emb, eager_attention_forward

DEST = Path(__file__).parent / 'test-vectors/ergo'
PIN = '626e62ef889c9b77c4d1425e076b17ee098ae925'

def main():
    origin = json.loads(importlib.metadata.distribution("transformers").read_text("direct_url.json") or "{}")
    if origin.get("vcs_info", {}).get("commit_id") != PIN:
        raise RuntimeError(f"Generate fixtures with the pinned Transformers commit {PIN}")
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    config = ErgoConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
        shared_intermediate_size=64, first_dense_intermediate_size=64,
        num_hidden_layers=4, sliding_window=4)
    config._attn_implementation = 'eager'
    config._experts_implementation = 'eager'
    for layer in (0, 1, 3):
        torch.manual_seed(700 + layer)
        block = ErgoDecoderLayer(config, layer).eval()
        # Deliberately nontrivial learned scales/gates and expert routing bias.
        with torch.no_grad():
            for name, param in block.named_parameters():
                if param.ndim >= 2:
                    param.normal_(0, 0.13)
                elif 'gate.weight' in name:
                    param.copy_(torch.linspace(-3, 3, param.numel()))
                else:
                    param.uniform_(0.5, 1.5)
            if layer:
                block.mlp.gate.e_score_correction_bias.copy_(torch.tensor([0.5, -0.2, 0.1, -0.05]))
        x = torch.randn(1, 9, 32)
        positions = torch.arange(9).unsqueeze(0)
        rotary = ErgoRotaryEmbedding(config)
        pe = rotary(x, positions, 'sliding_attention') if layer != 3 else None
        visible = positions.T >= positions
        if layer != 3:
            visible &= positions.T - positions < 4
        mask = torch.where(visible, 0.0, -torch.inf)[None, None]
        tensors = {}
        def hook(name):
            def save(module, inputs, output):
                tensors[name] = (output[0] if isinstance(output, tuple) else output).detach()
            return save
        for name in ('self_attn', 'mlp', 'attention_residual_gate', 'pre_feedforward_layernorm'):
            getattr(block, name).register_forward_hook(hook('expected.' + name))
        with torch.no_grad():
            out = block(x, position_embeddings=pe, attention_mask=mask)
            tensors['input'] = x
            tensors['expected.output'] = out
            if layer:
                inp = tensors['expected.pre_feedforward_layernorm']
                _, weights, ids = block.mlp.gate(inp)
                # Sort to compare routes independently of torch.topk's output order.
                ids, order = ids.sort(dim=-1)
                tensors['expected.ids'] = ids.float()
                tensors['expected.weights'] = weights.gather(-1, order)
        for name, tensor in block.state_dict().items():
            if name.endswith('experts.up_proj') or name.endswith('experts.down_proj'):
                tensor = tensor.transpose(-1, -2)  # row-major GEMV, unlike HF expert projections
            tensors[name] = tensor
        blob = bytearray()
        manifest = []
        for name, value in sorted(tensors.items()):
            blob.extend(b'\0' * (-len(blob) % 16))
            values = value.contiguous().float().flatten().tolist()
            import struct
            data = struct.pack('<' + 'f' * len(values), *values)
            manifest.append(f'{name} {len(blob)} {len(values)}\n')
            blob.extend(data)
        base = DEST / f'layer{layer}'
        base.with_suffix('.bin').write_bytes(blob)
        base.with_suffix('.txt').write_text(''.join(manifest))
        print(f'{base}: {len(blob)} bytes sha256={hashlib.sha256(blob).hexdigest()}')
    # Real head width, GQA ratio, and long-position phase checks without
    # allocating the released model's projection matrices.
    torch.manual_seed(128)
    ac = ErgoConfig(hidden_size=2048, num_attention_heads=16, num_key_value_heads=2, sliding_window=4)
    qkv = torch.randn(1, 9, 20, 128)
    qn, kn = ErgoRMSNorm(128, 1e-12), ErgoRMSNorm(128, 1e-12)
    with torch.no_grad():
        qn.weight.uniform_(0.5, 1.5); kn.weight.uniform_(0.5, 1.5)
    tensors = {'qkv':qkv, 'qn':qn.weight.detach(), 'kn':kn.weight.detach()}
    for kind, start in (('local',0), ('long',1048567), ('global',0)):
        positions = torch.arange(start,start+9).unsqueeze(0)
        q, k, v = qkv.split((16,2,2),dim=-2)
        with torch.no_grad():
            q = qn(q).transpose(1,2); k = kn(k).transpose(1,2); v = v.transpose(1,2)
            if kind != 'global':
                cos,sin = ErgoRotaryEmbedding(ac)(qkv,positions,'sliding_attention')
                q,k = apply_rotary_pos_emb(q,k,cos,sin)
            visible = positions.T >= positions
            if kind != 'global': visible &= positions.T-positions < 4
            mask = torch.where(visible,0.0,-torch.inf)[None,None]
            result,_ = eager_attention_forward(SimpleNamespace(num_key_value_groups=8,training=False),q,k,v,mask,128**-0.5)
            # The native ring is warmed for three tokens before checking long
            # positions, so all four visible keys have been populated.
            tensors['expected.'+kind] = result.reshape(9,2048)[3:]
    blob=bytearray();manifest=[]
    for name,value in sorted(tensors.items()):
        blob.extend(b'\0'*(-len(blob)%16))
        data=value.detach().contiguous().float().numpy().tobytes()
        manifest.append(f'{name} {len(blob)} {len(data)//4}\n');blob.extend(data)
    (DEST/'attention.bin').write_bytes(blob)
    (DEST/'attention.txt').write_text(''.join(manifest))
    (DEST / 'provenance.json').write_text(json.dumps(dict(
        transformers_commit=PIN, transformers=transformers.__version__, torch=torch.__version__,
        seed='700 + layer', dtype='float32', hidden=32, tokens=9, local_window=4,
        attention_head_dim=128, attention_gqa_ratio=8, attention_long_start=1048567,
        layers=[0, 1, 3], reference='transformers.models.ergo.modeling_ergo.ErgoDecoderLayer',
        weights='synthetic; no released checkpoint weights'), indent=2) + '\n')

if __name__ == '__main__':
    main()
