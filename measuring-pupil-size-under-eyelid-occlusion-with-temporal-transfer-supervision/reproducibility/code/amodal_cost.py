"""Parameter count and inference throughput (paper). Batch 1 and batch 32, bf16 autocast, 320x240 input, RTX 5070 (shared GPU; indicative)."""
import sys, time, json
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
import amodal_train2 as M2

def bench(net, bs, n=50):
    x = torch.randn(bs, 1, 240, 320, device='cuda'); net.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for _ in range(10): net(x)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(n): net(x)
        torch.cuda.synchronize()
    return bs * n / (time.time() - t)

def main():
    res = {}
    for name, net in [('unet_tts', M.Net(0)), ('unet_couple', M.Net(1)), ('ellseg', M2.EllSegNet())]:
        net = net.cuda(); p = sum(q.numel() for q in net.parameters())
        res[name] = dict(params_M=p / 1e6, fps_bs1=bench(net, 1), fps_bs32=bench(net, 32)); print(name, res[name], flush=True); del net; torch.cuda.empty_cache()
    res['gpu'] = torch.cuda.get_device_name(0)
    (M.OUT / 'cost.json').write_text(json.dumps(res, indent=1), encoding='utf8')

if __name__ == '__main__':
    main()
