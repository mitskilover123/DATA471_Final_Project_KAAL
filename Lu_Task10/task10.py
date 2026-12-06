import numpy as np
import argparse
import sys
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import os

## same seed as the notebook
rand_seed = 430
# modify to fit computer or else everything breaks
nb_cpu = min(4, os.cpu_count())


def main():
    parser = argparse.ArgumentParser(description="Final Project Task 10: EuroSAT-Lite land use classification with a CNN.")
    method = parser.add_mutually_exclusive_group(required=True)

    method.add_argument("--train", action="store_true", help="Train a CNN from trainx and trainy")
    method.add_argument("--predict", action="store_true", help="Run prediction on a dev/test set using a trained model")

    parser.add_argument("--trainx", type=str, help="Path to training inputs (.X file)")
    parser.add_argument("--trainy", type=str, help="Path to training targets (.CT file, class labels)")
    parser.add_argument("--devx", type=str, help="Path to dev/test inputs (.X file)")
    parser.add_argument("--devy", type=str, help="Path to dev targets (.CT file, class labels), optional in train mode")
    parser.add_argument("--model", type=str, help="Path to model file to be written (train) or read (predict), default task10_cnn.pth", default="task10_cnn.pth")
    parser.add_argument("--preds", type=str, help="Path to write predictions (predict), .CT format")
    parser.add_argument("--width", type=int, help="Number of filters in the first block, default 32", default=32)
    parser.add_argument("--dropout", type=float, help="Dropout before the last layer, default 0.3", default=0.3)
    parser.add_argument("--lr", type=float, help="Learning rate, default 0.001", default=1e-3)
    parser.add_argument("--weight_decay", type=float, help="AdamW weight decay, default 0.0005", default=5e-4)
    parser.add_argument("--mb", type=int, help="Minibatch size, default 64", default=64)
    parser.add_argument("--epochs", type=int, help="Max number of epochs, default 60", default=60)
    parser.add_argument("--patience", type=int, help="Early stopping patience in number of epochs without val improvement, default 10", default=10)
    parser.add_argument("--no_augment", action="store_true", help="Turn off the random turns/flips during training")

    args = parser.parse_args()

    if args.train:
        if any(v is None for v in (args.trainx, args.trainy)):
            print("a required argument for current mode (trainx or trainy) is missing", file=sys.stderr)
            sys.exit(1)
        train(args)
    elif args.predict:
        if any(v is None for v in (args.devx, args.preds)):
            print("a required argument for current mode (devx or preds) is missing", file=sys.stderr)
            sys.exit(1)
        predict(args)


## a thank you to pytorch docs beginner tutorials...
## conv -> bn -> relu -> repeat -> pool, three times
class Net(nn.Module):
    def __init__(self, width=32, dropout=0.3, num_classes=5):
        super().__init__()
        w = width

        # block 1: 3 colors in -> w filters. padding=1 keeps the image at 32x32
        self.conv1 = nn.Conv2d(3, w, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(w)
        self.conv2 = nn.Conv2d(w, w, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(w)

        # block 2: w -> 2w filters
        self.conv3 = nn.Conv2d(w, 2 * w, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(2 * w)
        self.conv4 = nn.Conv2d(2 * w, 2 * w, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(2 * w)

        # block 3: 2w -> 4w filters
        self.conv5 = nn.Conv2d(2 * w, 4 * w, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(4 * w)
        self.conv6 = nn.Conv2d(4 * w, 4 * w, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(4 * w)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(dropout)
        # like program 3
        self.fc1 = nn.Linear(4 * w, num_classes)

    def forward(self, x):
        # 32x32 -> 16x16
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)

        # 16x16 -> 8x8
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)

        # 8x8 -> 4x4
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.pool(x)

        # average each 4x4 map -> one number per filter
        x = x.mean(dim=(2, 3))
        x = self.dropout(x)
        x = self.fc1(x)
        return x


def to_images(X):
    imgs = X.reshape(-1, 32, 32, 3).transpose(0, 3, 1, 2)
    return torch.tensor(imgs, dtype=torch.float32)


def normalize(images, channel_mean, channel_std):
    # colors centered at 0, spread is 1
    return (images - channel_mean.view(1, 3, 1, 1)) / channel_std.view(1, 3, 1, 1)


def random_augment(images):
    # help the model by augmenting the data
    turns = int(torch.randint(4, (1,)))
    images = torch.rot90(images, turns, dims=(2, 3))
    if torch.rand(1) < 0.5:
        images = torch.flip(images, dims=(3,))
    return images


def all_augment(images):
    # 4 turns x 2 (mirrored or not) = 8 different versions
    versions = []
    for turns in range(4):
        turned = torch.rot90(images, turns, dims=(2, 3))
        versions.append(turned)
        versions.append(torch.flip(turned, dims=(3,)))
    return versions


def net_predict(net, images, average_rotations=False, batch_size=256):
    net.eval()
    all_probs = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size]
            versions = all_augment(batch) if average_rotations else [batch]
            probs = sum(F.softmax(net(v), dim=1) for v in versions) / len(versions)
            all_probs.append(probs)
    return torch.cat(all_probs).argmax(dim=1).numpy()


def train(args):
    torch.manual_seed(rand_seed)
    np.random.seed(rand_seed)
    torch.set_num_threads(nb_cpu)

    X_train = np.loadtxt(args.trainx) / 255.0
    y_train = np.loadtxt(args.trainy, dtype=int)

    ## checking for overfitting, 15% of train for validation
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.15,
                                                stratify=y_train, random_state=rand_seed)

    train_images = to_images(X_tr)
    val_images = to_images(X_val)
    ## one mean and std per color, only from train
    channel_mean = train_images.mean(dim=(0, 2, 3))
    channel_std = train_images.std(dim=(0, 2, 3))
    train_images = normalize(train_images, channel_mean, channel_std)
    val_images = normalize(val_images, channel_mean, channel_std)

    trainset = TensorDataset(train_images, torch.tensor(y_tr, dtype=torch.long))
    trainloader = DataLoader(trainset, batch_size=args.mb, shuffle=True)

    torch.manual_seed(rand_seed)
    net = Net(width=args.width, dropout=args.dropout)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1, best_weights, best_epoch, bad_epochs = -1.0, None, 0, 0
    for epoch in range(args.epochs):
        net.train()
        running_loss = 0.0
        for i, (inputs, labels) in enumerate(trainloader):
            if not args.no_augment:
                inputs = random_augment(inputs)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(inputs)
        scheduler.step()

        ## check on val once per epoch
        val_pred = net_predict(net, val_images)
        val_f1 = f1_score(y_val, val_pred, average="macro")
        print(f"[epoch {epoch + 1:2d}] train loss: {running_loss / len(trainset):.3f}  val F1: {val_f1:.3f}")

        ## checkpoint the best, stop if val stops improving (same as prog3/4)
        if val_f1 > best_f1:
            best_f1, best_weights, best_epoch, bad_epochs = val_f1, copy.deepcopy(net.state_dict()), epoch + 1, 0
        else:
            bad_epochs += 1
            if bad_epochs > args.patience:
                print("stop right there!!!")
                break
    print(f"Finished Training -- best val F1 {best_f1:.3f} at epoch {best_epoch}")
    net.load_state_dict(best_weights)

    torch.save({"state_dict": net.state_dict(),
                "channel_mean": channel_mean, "channel_std": channel_std,
                "width": args.width, "dropout": args.dropout}, args.model)

    if args.devx is not None and args.devy is not None:
        X_dev = np.loadtxt(args.devx) / 255.0
        y_dev = np.loadtxt(args.devy, dtype=int)
        dev_pred = net_predict(net, normalize(to_images(X_dev), channel_mean, channel_std), average_rotations=True)
        print(f"dev macro F1 = {f1_score(y_dev, dev_pred, average='macro'):.3f}")


def predict(args):
    torch.set_num_threads(nb_cpu)
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    net = Net(width=checkpoint["width"], dropout=checkpoint["dropout"])
    net.load_state_dict(checkpoint["state_dict"])

    ## never shuffle, line i of preds has to be row i of devx
    X = np.loadtxt(args.devx) / 255.0
    images = normalize(to_images(X), checkpoint["channel_mean"], checkpoint["channel_std"])
    preds = net_predict(net, images, average_rotations=True)
    np.savetxt(args.preds, preds, fmt="%d")


if __name__ == "__main__":
    main()
