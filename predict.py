"""使用训练得到的 best.pt 预测 MNIST 测试图或自定义图片。"""
import argparse
import torch
from PIL import Image, ImageOps
from torchvision.datasets import MNIST
from torchvision.transforms.functional import to_tensor
from model import CNN


def main():
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint')
    p.add_argument('--root',default='./data')
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--image')
    p.add_argument('--invert',action='store_true')
    args = p.parse_args()
    net = CNN()
    net.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True))
    net.eval()
    if args.image:
        img = Image.open(args.image).convert('L').resize((28,28))
        if args.invert:
            img = ImageOps.invert(img)
    else:
        img, label = MNIST(args.root,train=False,download=True)[args.index]
        print('真实数字',label)
    with torch.no_grad():
        logits,_ = net(to_tensor(img)[None])
        prob = logits.softmax(1)[0]
        print('预测数字',prob.argmax().item())
        for i,value in enumerate(prob):
            print(i, f'{value.item():.2%}')


if __name__ == '__main__':
    main()
