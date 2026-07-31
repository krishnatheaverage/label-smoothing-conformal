"""
train_and_log.py -- FMLDS 2026: train compact CNNs on CIFAR-10 (clean labels) across
label-smoothing levels, logging per-epoch TEST-set softmax probabilities.

One harness, two papers:
  * label-smoothing x conformal-adaptivity  (compare eps at matched accuracy)
  * conformal-checkpoint-timing              (set-size-vs-epoch trajectory, eps=0)

Data: CIFAR-10 from the cached CIFAR-10N npz (has clean labels + a real 10k test set).
No torchvision needed. Runs on MPS (Apple Silicon), falls back to CPU.

Outputs one npz per (eps, seed) run into results/:
    probs_eps{eps}_seed{s}.npz  with:
        P     float16 (E, N_test, 10)  per-epoch test softmax probabilities
        acc   float32 (E,)             per-epoch test top-1 accuracy
        eps, seed, epochs scalars
Also writes results/labels.npz once (yte).

Config via env:
    FAST=1        tiny smoke config (fast sanity run)
    EPS_LIST      comma list, default "0.0,0.05,0.1,0.2"
    SEEDS         comma list, default "0,1"
    EPOCHS        default 30
    N_TRAIN       training subset size, default 20000
"""
import os, sys, json, time
import numpy as np
import torch, torch.nn as nn

D = os.environ.get("CIFAR_NPZ_DIR", os.path.expanduser("~/calibration-culprits/data/cifar"))
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(R, exist_ok=True)

FAST = os.environ.get("FAST", "0") == "1"
EPS_LIST = [float(x) for x in os.environ.get("EPS_LIST", "0.0,0.05,0.1,0.2").split(",")]
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1").split(",")]
EPOCHS = int(os.environ.get("EPOCHS", "30"))
N_TRAIN = int(os.environ.get("N_TRAIN", "20000"))
if FAST:
    EPS_LIST = [0.0, 0.1]; SEEDS = [0]; EPOCHS = 4; N_TRAIN = 4000

DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def load_data():
    d = np.load(os.path.join(D, "cifar10n.npz"))
    X, yclean = d["X"], d["clean"]          # (50000,32,32,3) uint8, clean labels
    Xte, yte = d["Xte"], d["yte"]
    def prep(A):
        A = A.astype(np.float32) / 255.0
        A = (A - CIFAR_MEAN) / CIFAR_STD
        return np.transpose(A, (0, 3, 1, 2)).copy()   # NCHW
    return prep(X), yclean.astype(np.int64), prep(Xte), yte.astype(np.int64)


class SmallCNN(nn.Module):
    def __init__(self, feat=128, k=10):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.body = nn.Sequential(blk(3, 32), blk(32, 64), blk(64, feat),
                                  nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(feat, k)

    def forward(self, x):
        return self.head(self.body(x))


def augment(xb, gen):
    # cheap on-the-fly: random horizontal flip + 4px reflect-pad random crop
    if torch.rand(1, generator=gen).item() < 0.5:
        xb = torch.flip(xb, dims=[3])
    pad = nn.functional.pad(xb, (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (1,), generator=gen).item()
    j = torch.randint(0, 9, (1,), generator=gen).item()
    return pad[:, :, i:i + 32, j:j + 32]


@torch.no_grad()
def eval_probs(model, Xte_t, yte, bs=1000):
    model.eval()
    outs = []
    for s in range(0, Xte_t.shape[0], bs):
        xb = Xte_t[s:s + bs].to(DEV)
        outs.append(torch.softmax(model(xb), dim=1).float().cpu().numpy())
    P = np.concatenate(outs, 0)
    acc = float((P.argmax(1) == yte).mean())
    return P, acc


def run_one(eps, seed, Xtr, ytr, Xte_t, yte):
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    idx = np.random.RandomState(seed).permutation(Xtr.shape[0])[:N_TRAIN]
    Xt = torch.from_numpy(Xtr[idx]); yt = torch.from_numpy(ytr[idx])
    model = SmallCNN().to(DEV)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1,
                                                epochs=EPOCHS, steps_per_epoch=max(1, N_TRAIN // 256))
    lossf = nn.CrossEntropyLoss(label_smoothing=eps)
    bs = 256
    P_hist = np.zeros((EPOCHS, Xte_t.shape[0], 10), dtype=np.float16)
    acc_hist = np.zeros(EPOCHS, dtype=np.float32)
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(Xt.shape[0], generator=gen)
        for s in range(0, Xt.shape[0], bs):
            b = perm[s:s + bs]
            xb = augment(Xt[b].to(DEV), gen); yb = yt[b].to(DEV)
            opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward(); opt.step()
            try:
                sched.step()
            except Exception:
                pass
        P, acc = eval_probs(model, Xte_t, yte)
        P_hist[ep] = P.astype(np.float16); acc_hist[ep] = acc
        print(f"  eps={eps} seed={seed} ep={ep+1}/{EPOCHS} acc={acc:.4f}", flush=True)
    out = os.path.join(R, f"probs_eps{eps}_seed{seed}.npz")
    np.savez_compressed(out, P=P_hist, acc=acc_hist, eps=eps, seed=seed, epochs=EPOCHS)
    print(f"  saved {out}", flush=True)


def main():
    t0 = time.time()
    print(f"device={DEV} FAST={FAST} eps={EPS_LIST} seeds={SEEDS} epochs={EPOCHS} n_train={N_TRAIN}", flush=True)
    Xtr, ytr, Xte, yte = load_data()
    Xte_t = torch.from_numpy(Xte)
    np.savez_compressed(os.path.join(R, "labels.npz"), yte=yte)
    for eps in EPS_LIST:
        for seed in SEEDS:
            run_one(eps, seed, Xtr, ytr, Xte_t, yte)
    print(f"DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
