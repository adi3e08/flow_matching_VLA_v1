import os
# import zarr
import argparse
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from src.model import FlowMatchingPolicy
from src.utils import add_expt_config

def parse_args():
    parser = argparse.ArgumentParser("Flow matching")
    parser.add_argument("--expt", type=str, default="expt_1", help="expt name")
    parser.add_argument("--seed", type=int, default=0, help="seed")
    parser.add_argument("--ckpt", type=str, default="15.ckpt")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction)
    arglist = parser.parse_args()
    arglist = add_expt_config(arglist)
    return arglist

def main():
    arglist = parse_args()

    np.random.seed(arglist.seed)
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(arglist.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if arglist.dataset == "metaworld":
        from src.metaworld_dataset import MetaworldProcessedDataset, MetaworldSampler, get_metaworld_stats
        train_data = MetaworldProcessedDataset(arglist, "train")
        train_sampler = MetaworldSampler(arglist, train_data)
        train_stats = get_metaworld_stats(train_data, train_sampler)

    # test_data = ProcessedDataset(arglist, "test")
    # test_sampler = Sampler(arglist, test_data)

    if torch.cuda.is_available():
        num_workers=2
        pin_memory=True
    else:
        num_workers=0
        pin_memory=False
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=arglist.batch_size, sampler=train_sampler, 
                                               num_workers=num_workers, pin_memory=pin_memory) # spawn for zarr
    # test_loader = torch.utils.data.DataLoader(test_data, batch_size=arglist.batch_size, sampler=test_sampler, 
    #                                           num_workers=num_workers, pin_memory=pin_memory)

    model = FlowMatchingPolicy(arglist, train_stats).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    
    model_dir = os.path.join("./models", arglist.expt)
    results_dir = os.path.join("./results", arglist.expt)
    if arglist.resume:
        checkpoint = torch.load(os.path.join(model_dir, arglist.ckpt), map_location=device)
        start_epoch = checkpoint['epoch'] + 1
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
    else:
        start_epoch = 0
        os.mkdir(model_dir)
        os.mkdir(results_dir)
    writer = SummaryWriter(log_dir=results_dir)

    # Loop over epochs
    # best_test_loss = np.inf
    for epoch in range(start_epoch, arglist.epochs):
        print(epoch)
        # Training
        model.train()
        train_loss = []
        for O, A in train_loader:
            device_O = {k: v.to(device) for k, v in O.items()}
            A = A.to(device)
            loss = model.loss(device_O, A)
            optimizer.zero_grad()
            loss.backward()
            # torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss.append(loss.item())
        train_loss = np.array(train_loss).mean()
        writer.add_scalar('train_loss', train_loss, epoch)

        # # Testing
        # model.eval()
        # test_loss = []
        # for O, A in test_loader:
        #     device_O = {k: v.to(device) for k, v in O.items()}
        #     A = A.to(device)
        #     with torch.no_grad():
        #         loss = model.loss(device_O, A)
        #     test_loss.append(loss.item())
        # test_loss = np.array(test_loss).mean()
        # writer.add_scalar('test_loss', test_loss, epoch)
        # if test_loss < best_test_loss:
        #     torch.save({'model' : model.state_dict(),
        #                 'optimizer' : optimizer.state_dict(), 
        #                 'epoch' : epoch}, os.path.join(model_dir, "best.ckpt"))
        #     best_test_loss = test_loss
        
        # if epoch == arglist.epochs-1:
        if epoch % 5 == 0 or epoch == arglist.epochs-1:
            torch.save({'model' : model.state_dict(),
                        'optimizer' : optimizer.state_dict(), 
                        'epoch' : epoch}, os.path.join(model_dir, str(epoch)+".ckpt"))

    writer.close()

if __name__ == '__main__':
    main()
