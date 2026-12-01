"""Extract one real Ergo expert without downloading a checkpoint shard.

Run with a torch/transformers environment (see tests/ergo_reference.py):
  python gguf-tools/ergo_probe.py --output /tmp/ergo-expert
Writes an experimental two-matrix GGUF-block pack, NOT a loadable model GGUF.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import urllib.request

REPO = 'Amazon-FMR/Ergo'
REVISION = '5700ec7df58ec686f71aff5705e640c03aa530f9'

def pack_mxfp4(codes, scales):
    if not codes or len(codes) != len(scales)*16:
        raise ValueError('expected one scale per 16 packed FP4 bytes (32 values)')
    out = bytearray(len(scales)*17)
    for block, scale in enumerate(scales):
        src = codes[block*16:(block+1)*16]
        off = block*17
        out[off] = scale
        # HF nibbles are consecutive values; GGUF pairs values j and j+16.
        for j in range(8):
            out[off+1+2*j] = (src[j]&15) | ((src[j+8]&15)<<4)
            out[off+2+2*j] = (src[j]>>4) | (src[j+8]&240)
    return out

def fetch(path, start=None, size=None):
    url=f'https://huggingface.co/{REPO}/resolve/{REVISION}/{path}'
    headers={}
    if start is not None:
        url+=f'?probe_range={start}-{start+size-1}'
        headers['Range']=f'bytes={start}-{start+size-1}'
    with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=90) as response:
        if start is not None:
            expected=f'bytes {start}-{start+size-1}/'
            if response.status!=206 or not response.headers.get('Content-Range','').startswith(expected):
                raise RuntimeError('server did not honor bounded range request')
        data=response.read(size+1 if size is not None else -1)
    if size is not None and len(data)!=size: raise RuntimeError('range length mismatch')
    return data

def extract(output, layer, expert):
    import torch
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors
    torch.set_num_threads(4)
    index=json.loads(fetch('model.safetensors.index.json'))['weight_map']
    tensors={}
    prefix=f'layers.{layer}.feed_forward.'
    names=['up_proj','up_proj_scale','down_proj','down_proj_scale','expert_output_norm.scale']
    headers={}
    for name in names:
        key=prefix+name; shard=index[key]
        if shard not in headers:
            length=struct.unpack('<Q',fetch(shard,0,8))[0]
            if length>16*1024*1024: raise ValueError('unexpected header length')
            headers[shard]=(length+8,json.loads(fetch(shard,8,length)))
        base,header=headers[shard]; info=header[key]
        shape=info['shape']
        if shape[0]!=256 or not 0<=expert<shape[0]: raise ValueError('expert id or shape')
        start,end=info['data_offsets']; size=(end-start)//shape[0]
        print(f'Fetching {key}, expert {expert}: {size/2**20:.3f} MiB',flush=True)
        data=fetch(shard,base+start+expert*size,size)
        tensors[name]=(data,shape[1:])
    weights={}; dims={}; packed={}
    for name in ('up_proj','down_proj'):
        data,shape=tensors[name]; scales,scale_shape=tensors[name+'_scale']
        rows,halfcols=shape; cols=halfcols*2
        if scale_shape!=[rows,cols//32]: raise ValueError('unexpected scale shape')
        # Use the official dequantizer as the numerical oracle, independently
        # of the GGUF nibble conversion under test.
        blocks=torch.frombuffer(bytearray(data),dtype=torch.uint8).reshape(1,rows,cols//32,16)
        scale_tensor=torch.frombuffer(bytearray(scales),dtype=torch.uint8).reshape(1,rows,cols//32)
        weights[name]=convert_moe_packed_tensors(blocks,scale_tensor,dtype=torch.float32)[0].T
        dims[name]=[cols,rows]
        packed[name]=pack_mxfp4(data,scales)
    d,h=dims['up_proj']
    if dims['down_proj']!=[h,d]: raise ValueError('incompatible expert dimensions')
    norm=torch.frombuffer(bytearray(tensors['expert_output_norm.scale'][0]),dtype=torch.float32)
    if norm.numel()!=d: raise ValueError('unexpected expert norm')
    torch.manual_seed(125)
    x=torch.randn(d)
    with torch.no_grad():
        mid=torch.relu(weights['up_proj']@x).square()
        raw=weights['down_proj']@mid
        expected=torch.nn.functional.rms_norm(raw,(d,),norm,1e-12)
    blob=bytearray(); manifest=[]
    items=dict(up=packed['up_proj'],down=packed['down_proj'],norm=norm.numpy().tobytes(),
        input=x.numpy().tobytes(),**{'expected.mid':mid.numpy().tobytes(),'expected.raw':raw.numpy().tobytes(),
                                  'expected.output':expected.numpy().tobytes()})
    for name,data in items.items():
        blob.extend(b'\0'*(-len(blob)%16));manifest.append(f'{name} {len(blob)} {len(data)}\n');blob.extend(data)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.with_suffix('.bin').write_bytes(blob)
    output.with_suffix('.txt').write_text(''.join(manifest))
    output.with_suffix('.json').write_text(json.dumps(dict(repo=REPO,revision=REVISION,layer=layer,
        expert=expert,hidden=d,intermediate=h,format='GGUF MXFP4 blocks; two row-major matrices',
        sha256=hashlib.sha256(blob).hexdigest(),reference='Transformers convert_moe_packed_tensors + FP32 torch expert'),indent=2)+'\n')
    print(f'Wrote {output}: {len(blob)/2**20:.3f} MiB, dims {d} -> {h} -> {d}',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--layer',type=int,choices=range(1,64),default=1)
    parser.add_argument('--expert',type=int,choices=range(256),default=0)
    args=parser.parse_args();extract(args.output,args.layer,args.expert)
