"""Train the distance network. Honest test: leave-one-recording-out (train on the others, score on the
held-out one), then a final model on everything, exported to ONNX for the GAP8 tools.

  ~/crazyflie/nn-env/bin/python ~/crazyflie/nn/train.py
"""
import json, os, time
import numpy as np
import torch
import torch.nn.functional as Fn

from model import DistNet, macs

HERE = os.path.dirname(os.path.abspath(__file__))
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.manual_seed(0); np.random.seed(0)
EPOCHS = 60


def augment(x):
    """x: B,1,H,W in 0..1 - lighting, noise, blur, small shifts and left-right flips (distance unchanged)."""
    B = x.shape[0]
    x = x * torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.7, 1.3) + torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.1, 0.1)
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    dx, dy = np.random.randint(-8, 9), np.random.randint(-6, 7)
    x = torch.roll(x, (dy, dx), (2, 3))
    if np.random.rand() < 0.3:
        x = Fn.avg_pool2d(x, 3, 1, 1)
    x = x + 0.02 * torch.randn_like(x)
    return x.clamp(0, 1)


def fit(Xtr, ytr, epochs=EPOCHS):
    m = DistNet().to(dev)
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * ((len(Xtr) + 31) // 32))
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 32):
            idx = perm[i:i + 32]
            xb, yb = augment(Xtr[idx].to(dev)), ytr[idx].to(dev)
            loss = Fn.smooth_l1_loss(m(xb), yb, beta=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m


def predict(m, X):
    m.eval()
    with torch.no_grad():
        return torch.cat([m(X[i:i + 128].to(dev)).cpu() for i in range(0, len(X), 128)]).exp().numpy() * 100   # cm


def score(pred, true):
    r = pred / true
    return {'median_ratio': float(np.median(r)), 'q25': float(np.percentile(r, 25)), 'q75': float(np.percentile(r, 75)),
            'within_20pct': float(np.mean(np.abs(r - 1) <= 0.2)), 'corr': float(np.corrcoef(pred, true)[0, 1])}


def main():
    d = np.load(os.path.join(HERE, 'data', 'dataset.npz'))
    X = torch.tensor(d['images'], dtype=torch.float32)[:, None] / 255.0
    y = torch.tensor(np.log(d['dist_cm'] / 100.0), dtype=torch.float32)
    seq, names = d['seq'], list(d['names'])
    print(f'{len(X)} images, {len(names)} recordings, device {dev}; network: '
          f'{sum(p.numel() for p in DistNet().parameters())/1e3:.0f}k weights, {macs(DistNet())/1e6:.1f} M multiply-adds per image\n')
    print(f'{"held-out recording":20s} {"network: pred/real median [middle half]":>40s} {"within 20%":>11s} {"corr":>6s} | {"guess-the-average":>18s}')
    results = {}
    for s, name in enumerate(names):
        tr, te = seq != s, seq == s
        t0 = time.time()
        m = fit(X[tr], y[tr])
        p = predict(m, X[te]); t = d['dist_cm'][te]
        sc = score(p, t)
        base = score(np.full_like(t, np.exp(y[tr].mean().item()) * 100), t)
        results[name] = {'net': sc, 'constant': base}
        print(f'{name:20s} {sc["median_ratio"]:>25.2f} [{sc["q25"]:.2f}-{sc["q75"]:.2f}] {sc["within_20pct"]*100:>10.0f}% {sc["corr"]:>6.2f} | '
              f'{base["within_20pct"]*100:>10.0f}% within 20%   ({time.time()-t0:.0f} s)')
    allw = np.mean([r['net']['within_20pct'] for r in results.values()]); allb = np.mean([r['constant']['within_20pct'] for r in results.values()])
    print(f'\naverage within 20%: network {allw*100:.0f}%  vs  guessing the average {allb*100:.0f}%')
    json.dump(results, open(os.path.join(HERE, 'data', 'loo_results.json'), 'w'), indent=1)
    print('\nTraining the final model on all recordings ...')
    m = fit(X, y).cpu().eval()
    torch.save(m.state_dict(), os.path.join(HERE, 'distnet.pt'))
    torch.onnx.export(m, torch.zeros(1, 1, 122, 162), os.path.join(HERE, 'distnet.onnx'),
                      input_names=['image'], output_names=['log_dist_m'], opset_version=13, dynamo=False)
    print('Saved nn/distnet.pt and nn/distnet.onnx')


if __name__ == '__main__':
    main()
