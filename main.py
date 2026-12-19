import argparse
import csv
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from torchvision.datasets import MNIST
from model import CNN
from losses import ntxent_loss, supcon_loss
#'baseline' cnn普通监督学习，已知正确标签
# 'limited' 少量标签监督学习，减少样本数
# 'unsup' 无监督对比学习 不知道标签，学习图像特征的相似性，再学习分类
#  'sup', 监督对比学习 知道正确标签，且已知分类
#  'joint',分类与无监督对比联合学习，已知标签，识别同一个标签下不同图像特征
#  'semi', 半监督对比学习，已知标签和未知标签共同学习


MODES = ['baseline', 'unsup', 'sup', 'semi', 'joint', 'limited']


def views(x):
    # 每张图独立采样旋转和平移，两次增强共享模型参数
    x = x.repeat(2, 1, 1, 1)
    theta = x.new_empty(len(x), 2, 3).uniform_(-0.14, 0.14)
    a = x.new_empty(len(x)).uniform_(-0.18, 0.18)
    theta[:, 0, 0] = theta[:, 1, 1] = a.cos()
    theta[:, 0, 1], theta[:, 1, 0] = -a.sin(), a.sin()
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


def image(data, idx):
    return data.data[idx].unsqueeze(1).to(device, torch.float32) / 255


def batches(mode, ids, labeled, unlabeled, size):
    pool = unlabeled if mode == 'semi' else labeled if mode == 'limited' else ids
    order = pool[torch.randperm(len(pool))]
    for idx in order.split(size):
        if len(idx) < 2:
            continue
        if mode == 'semi':
            yield labeled[torch.randperm(len(labeled))[:size]], idx
        elif mode == 'unsup':
            yield None, idx
        else:
            yield idx, None


def step(net, mode, data, lab, unlab, args):
    ce = sup = nt = torch.zeros((), device=device)
    if lab is not None:
        x, y = image(data, lab), data.targets[lab].to(device)
        if mode in ('baseline', 'limited', 'probe'):
            ce = F.cross_entropy(net.classifier(net.backbone(x)), y)
        else:
            logits, z = net(views(x))
            ce = F.cross_entropy(logits, y.repeat(2))
            if mode == 'joint':
                nt = ntxent_loss(z, args.tau)
            else:
                sup = supcon_loss(z, y, args.tau)
    if unlab is not None:
        _, z = net(views(image(data, unlab)))
        nt = ntxent_loss(z, args.tau)
    total = nt if mode == 'unsup' else ce + args.lam_sup * sup + args.lam_unsup * nt
    return total, ce, sup, nt


@torch.no_grad()
def evaluate(net, data, idx):
    net.eval()
    h = torch.cat([net.backbone(image(data, i)) for i in idx.split(256)])
    pred = net.classifier(h).argmax(1).cpu()
    return (pred == data.targets[idx]).float().mean().item() * 100, h


def run(mode, args, train, test, ids, val):
    torch.manual_seed(args.seed)
    net = CNN().to(device)
    k = int(len(ids) * args.ratio)
    lab, unlab = ids[:k], ids[k:]
    out = Path(args.out) / mode
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(dict(vars(args), experiment=mode,
        train_size=len(ids), labeled_pool=k, device=device, torch=str(torch.__version__)), indent=2))
    phases = ['unsup', 'probe'] if mode == 'unsup' else [mode]
    with (out / 'history.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['phase','epoch','loss','ce','supcon','ntxent','val_acc'])
        for phase in phases:
            if phase == 'probe':
                net.backbone.requires_grad_(False)
                net.head.requires_grad_(False)
            opt = torch.optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=args.lr)
            best = -1
            for epoch in range(1, 1 + (args.probe_epochs if phase == 'probe' else args.epochs)):
                net.train()
                stats = []
                for l, u in batches(phase, ids, lab, unlab, args.batch_size):
                    opt.zero_grad(set_to_none=True)
                    losses = step(net, phase, train, l, u, args)
                    losses[0].backward()
                    opt.step()
                    stats.append(torch.stack(losses).detach())
                avg = torch.stack(stats).mean(0)
                if not torch.isfinite(avg).all():
                    raise FloatingPointError('损失非有限值')
                acc = ''
                if phase != 'unsup':
                    acc, _ = evaluate(net, train, val)
                    if acc > best:
                        best = acc
                        torch.save(net.state_dict(), out / 'best.pt')
                row = [phase, epoch, *avg.tolist(), acc]
                print(*row, flush=True)
                writer.writerow(row)
                f.flush()
            if phase == 'unsup':
                torch.save(net.state_dict(), out / 'pretrain.pt')
    net.load_state_dict(torch.load(out / 'best.pt', map_location=device, weights_only=True))
    acc, h = evaluate(net, test, torch.arange(len(test)))
    print(mode, 'test %', acc, flush=True)
    with torch.no_grad():
        z = F.normalize(net.head(h[:1500]), dim=1)
    from report import draw
    draw(out, best, acc, h[:1500].cpu().numpy(), z.cpu().numpy(), test.targets[:1500].numpy())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=MODES + ['all'], default='all')
    p.add_argument('--root', default='./data')
    p.add_argument('--out', default='results')
    for name, default in dict(epochs=20, probe_epochs=10, batch_size=128, seed=42,
                              lr=0.001, tau=0.2, ratio=0.1, lam_sup=0.1, lam_unsup=0.1,
                              limit=0, threads=4).items():
        p.add_argument('--' + name, type=type(default), default=default)
    args = p.parse_args()
    if min(args.epochs,args.probe_epochs,args.threads) < 1 or args.batch_size < 2 or min(args.lr,args.tau) <= 0 or min(args.lam_sup,args.lam_unsup) < 0:
        p.error('请检查轮数、批量、线程数、学习率、温度和权重')
    torch.set_num_threads(args.threads)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.deterministic = True
    train = MNIST(args.root, train=True, download=True)
    test = MNIST(args.root, train=False, download=True)
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed))
    val, ids = order[:5000], order[5000:]
    if not 0 <= args.limit <= len(ids):
        p.error('limit 范围为 0 到 55000')
    ids = ids[:args.limit or len(ids)]
    if not 2 <= int(len(ids)*args.ratio) <= len(ids)-2:
        p.error('请调整 ratio 或 limit，保证两池各至少两个样本')
    modes = MODES if args.mode == 'all' else [args.mode]
    for mode in modes:
        run(mode, args, train, test, ids, val)
    from report import compare
    compare(Path(args.out), modes)
