
import sys, importlib.util, hashlib, json, torch
import torch.nn.functional as F
source = sys.argv[1]  # Path to the pinned official inference/vision.py.
assert hashlib.sha256(open(source,'rb').read()).hexdigest() == '5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c'
spec = importlib.util.spec_from_file_location('official_vision', source)
v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
torch.set_num_threads(1)
def values(t): return t.float().flatten().tolist()
def inp(n): return ((torch.arange(n,dtype=torch.int64)*37%257)-128).float()/64
out = {'revision':'08c8657f02291e11b6f6b63e0e16014f8e748518','vision_sha256':hashlib.sha256(open(source,'rb').read()).hexdigest(),'torch':torch.__version__, 'oracle':'official get_vision_cos_sin/apply_rotary; torch F.gelu(approximate=none), F.silu, F.scaled_dot_product_attention, F.pad/F.unfold; CPU only', 'rope':{}, 'attention':{}}
for mode in ['f32','bf16']:
    dtype = torch.float32 if mode=='f32' else torch.bfloat16
    x=inp(2*3*16*64).reshape(6,16,64).to(dtype)
    cos,sin=v.get_vision_cos_sin(2,3,32,10000.)
    out['rope'][mode]=values(v.apply_rotary(x,cos,sin))
edge=torch.tensor([-12.,-8.,-6.,-4.,-3.,-2.5,-2.,-1.5,-1.,-.75,-.5,-.25,-.125,-.01,-0.,0.,.01,.125,.25,.5,.75,1.,1.5,2.,2.5,3.,4.,6.,8.,12.,1.00390625,-1.00390625],dtype=torch.float32)
out['edge']=values(edge)
for mode in ['f32','bf16']:
    dtype=torch.float32 if mode=='f32' else torch.bfloat16
    x=edge.to(dtype); up=torch.roll(x,7)
    out['gelu_'+mode]=values(F.gelu(x, approximate='none'))
    out['swiglu_'+mode]=values(F.silu(x)*up)
for causal in [False,True]:
    q=inp(16*5*64).reshape(16,5,64).to(torch.bfloat16)
    k=torch.roll(q,19,-1); val=torch.roll(q,2,1)
    out['attention']['causal' if causal else 'full']=values(F.scaled_dot_product_attention(q,k,val,is_causal=causal))
out['unfold'] = []
for h,w in [(1,1),(2,4),(3,3),(4,5)]:
    x=inp(h*w*1024).reshape(h,w,1024).to(torch.bfloat16)
    padded=F.pad(x.permute(2,0,1),(0,-w%3,0,-h%3))
    result=F.unfold(padded.unsqueeze(0),3,stride=3).squeeze(0).T.contiguous()
    out['unfold'].append({'h':h,'w':w,'sha256':hashlib.sha256(result.float().numpy().tobytes()).hexdigest()})

out['rope_edges'] = []
for h,w in [(48,48),(3,3063),(1533,3)]:
    cos,sin=v.get_vision_cos_sin(h,w,32,10000.)
    for patch in sorted({0,w-1,(h//2)*w+w//2,(h-1)*w,h*w-1}):
        x=inp(1024).reshape(1,16,64)
        entry={'h':h,'w':w,'patch':patch}
        for mode in ['f32','bf16']:
            xx=x if mode=='f32' else x.to(torch.bfloat16)
            entry[mode]=values(v.apply_rotary(xx,cos[patch:patch+1],sin[patch:patch+1]))
        out['rope_edges'].append(entry)
out['real_widths']={'swiglu':2816,'gelu':5120,'unfold_channels':1024,'warmup_grid':[48,48],'wide_grid':[3,3063],'tall_grid':[1533,3]}

print(json.dumps(out,separators=(',',':')))
