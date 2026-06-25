import os
import time
from tqdm import tqdm
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from model.bert import Bert
from data.dataset import get_dataloader, get_tokenizer

import torch
from torch.optim import AdamW
from transformers import get_polynomial_decay_schedule_with_warmup
from torch.utils.tensorboard import SummaryWriter
import argparse


def parse_args():
    # ============ 参数配置 ============
    parser = argparse.ArgumentParser(description='BERT MLM训练脚本（使用BertTokenizerFast分词器）')
    
    # 数据相关参数
    # parser.add_argument('--train_path', default=train_path, 
    #                     help='训练数据路径')
    # parser.add_argument('--val_path', default=val_path, 
    #                     help='验证数据路径')
    # parser.add_argument('--test_path', default=test_path, 
    #                     help='测试数据路径')
    # parser.add_argument('--tokenizer_path', default='./local_bert_tokenizer', 
    #                     help='BertTokenizerFast分词器路径')
    parser.add_argument('--output_path', default='./output', 
                        help='模型输出目录')
    
    parser.add_argument('--hidden', type=int, default=768, 
                        help='BERT隐藏层维度 (默认256，适合小显存)')
    parser.add_argument('--n_layers', type=int, default=12, 
                        help='Transformer层数 (默认4层)')
    parser.add_argument('--attn_heads', type=int, default=12, 
                        help='注意力头数 (默认4头)')
    parser.add_argument('--seq_len', type=int, default=200, 
                        help='最大序列长度 (默认128)')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=48, 
                        help='批次大小 (默认16)')
    parser.add_argument('--epochs', type=int, default=5, 
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=4e-5, 
                        help='学习率')
    parser.add_argument('--weight_decay', type=float, default=0.01, 
                        help='权重衰减')
    parser.add_argument('--warmup_steps', type=int, default=1000, 
                        help='学习率预热步数')
    
    # 设备配置
    parser.add_argument('--cuda', action='store_true', default=True, 
                        help='使用CUDA训练')
    parser.add_argument('--device', type=str, default="cuda", 
                        help='训练设备')
    parser.add_argument('--log_freq', type=int, default=10, 
                        help='日志打印频率')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_path, exist_ok=True)

    return args

def init_training():
    args = parse_args()

    model_postfix = f"L{args.n_layers}_H{args.hidden}_A{args.attn_heads}"

    summary_writer = SummaryWriter(f"logs_{model_postfix}")

    vocab_size = get_tokenizer().vocab_size
    train_dataloader = get_dataloader("train", batch_size=args.batch_size)
    val_dataloader = get_dataloader("val", batch_size=args.batch_size)
    test_dataloader = get_dataloader("test", batch_size=args.batch_size)

    model = Bert(num_layers=args.n_layers, embed_dim=args.hidden, num_heads=args.attn_heads, max_len=args.seq_len, vocab_size=vocab_size)
    model = model.to(args.device)
    print(model)

    # 统计参数数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total参数数量: {total_params / 1e6:.2f}M")

    checkpoint_path = os.path.join(args.output_path, f"model_{model_postfix}.pth")
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint["state_dict"])
        last_epoch = checkpoint["last_epoch"]
        print(f"已从{checkpoint_path}加载参数")
    else:
        last_epoch = -1

    # Optimizer
    # Split weights in two groups, one with weight decay and the other not.
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
            "initial_lr": args.lr
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
            "initial_lr": args.lr
        },
    ]
    # optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    optimizer = AdamW(optimizer_grouped_parameters)
    scheduler = get_polynomial_decay_schedule_with_warmup(optimizer,
                                                          args.warmup_steps,
                                                          int(args.epochs * len(train_dataloader)),
                                                          last_epoch=last_epoch)
                                                
    return {
        "args": args,
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "last_epoch": last_epoch,
        "checkpoint_path": checkpoint_path,
        "train_dataloader": train_dataloader,
        "val_dataloader": val_dataloader,
        "test_dataloader": test_dataloader,
        "summary_writer": summary_writer
    }


def train(params):
    args, model, optimizer, scheduler, last_epoch, train_dataloader, val_dataloader = \
            params["args"], params["model"], params["optimizer"], params["scheduler"], params["last_epoch"], params["train_dataloader"], params["val_dataloader"]
    summary_writer = params["summary_writer"]
    for epoch in range(last_epoch + 1, args.epochs):
    # return masked_inputs, masked_labels, segment_labels, is_nexts, padding_mask
        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{args.epochs}", leave=False, ncols=100)
        # for iteration, batch in enumerate(tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")):
        for iteration, batch in enumerate(progress_bar):
            batch = (t.to(args.device, non_blocking=True) for t in batch)
            masked_inputs, masked_labels, segment_labels, is_nexts, padding_mask = batch
            
            optimizer.zero_grad()
            mlm_outputs, nsp_outputs, loss, mlm_loss, nsp_loss = model(masked_inputs, segment_labels, masked_labels, is_nexts, padding_mask)
            loss.backward()
            optimizer.step()
            scheduler.step()


            if iteration % 10 == 0:
                mlm_acc, nsp_acc = accuracy(mlm_outputs, masked_labels, nsp_outputs, is_nexts)

                time_str = time.strftime('%H:%M:%S', time.localtime(time.time()))
                # print(f"{time_str}, Epoch {epoch}/{args.epochs}, iteration: {iteration}/{len(train_dataloader)}, " \
                #     f"Batch Loss: {loss.item():.4f}, MLM Loss: {mlm_loss.item():.4f}, NSP Loss: {nsp_loss.item():.4f},  " \
                #     f"MLM Acc: {mlm_acc.item():.4f}, NSP Acc: {nsp_acc.item():.4f}")
                # 4. 【核心】使用 set_postfix 动态更新进度条右侧的信息
                # :>10 表示右对齐，固定占用 10 个字符宽度；:.20 表示最大截断为 20 个字符
                # pbar.set_postfix({"loss": f"{loss:>10.4f}", "status": f"{status:.20s}"})
                progress_bar.set_postfix({
                    # 'Time': f'{time_str}', 
                    # 'Loss': f'{loss.item():.4f}', 
                    # 'MLM Loss': f'{mlm_loss.item():.4f}', 
                    # 'NSP Loss': f'{nsp_loss.item():.4f}', 
                    'MLM Acc': f'{mlm_acc*100:>8.2f}%',
                    'NSP Acc': f'{nsp_acc*100:>8.2f}%'
                })

                # 3. 关键配置：使用 tqdm.write 替代 print，让日志在上方滚动
                s = f"{time_str}, Epoch {epoch}/{args.epochs}, iteration: {iteration}/{len(train_dataloader)}, " \
                    f"Batch Loss: {loss.item():.4f}, MLM Loss: {mlm_loss.item():.4f}, NSP Loss: {nsp_loss.item():.4f},  " \
                    f"MLM Acc: {mlm_acc.item():.4f}, NSP Acc: {nsp_acc.item():.4f}"
                tqdm.write(s)

                # summary_writer.add_scalar("Loss/Train", loss.item(), epoch * len(train_dataloader) + iteration)
                # 将多个指标打包成字典一次性写入
                summary_writer.add_scalars(
                    main_tag="Train", 
                    tag_scalar_dict={"MLM Loss": mlm_loss.item(), "NSP Loss": nsp_loss.item(), "MLM Acc": mlm_acc.item(), "NSP Acc": nsp_acc.item(), "lr": scheduler.get_last_lr()[0]}, 
                    global_step=epoch * len(train_dataloader) + iteration
                )

        eval(params)

        torch.save({
            "state_dict": model.state_dict(),
            "last_epoch": epoch,
        }, params["checkpoint_path"])
    test(params)

def eval(params, epoch=0):
    args, model, val_dataloader = params["args"], params["model"], params["val_dataloader"]
    model.eval()
    summary_writer = params["summary_writer"]
    with torch.no_grad():
        total_loss = 0.0
        total_mlm_acc = 0.0
        total_nsp_acc = 0.0
        total_samples = 0
        for batch in val_dataloader:
            batch = (t.to(args.device) for t in batch)
            masked_inputs, masked_labels, segment_labels, is_nexts, padding_mask = batch
            mlm_outputs, nsp_outputs, loss, mlm_loss, nsp_loss = model(masked_inputs, segment_labels, masked_labels, is_nexts, padding_mask)
            mlm_acc, nsp_acc = accuracy(mlm_outputs, masked_labels, nsp_outputs, is_nexts)
            total_loss += loss.item() * masked_inputs.size(0)
            total_mlm_acc += mlm_acc.item() * masked_inputs.size(0)
            total_nsp_acc += nsp_acc.item() * masked_inputs.size(0)
            total_samples += masked_inputs.size(0)
        print(f"Eval Loss: {total_loss / total_samples:.4f}, MLM Acc: {total_mlm_acc / total_samples:.4f}, NSP Acc: {total_nsp_acc / total_samples:.4f}")
        summary_writer.add_scalars("Validation", 
                                   {"Loss": total_loss / total_samples, "MLM Acc": total_mlm_acc / total_samples, "NSP Acc": total_nsp_acc / total_samples}, 
                                   global_step=epoch)

def test(params):
    args, model, test_dataloader = params["args"], params["model"], params["test_dataloader"]
    model.eval()
    summary_writer = params["summary_writer"]
    with torch.no_grad():
        total_loss = 0.0
        total_mlm_acc = 0.0
        total_nsp_acc = 0.0
        total_samples = 0
        for batch in test_dataloader:
            batch = (t.to(args.device) for t in batch)
            masked_inputs, masked_labels, segment_labels, is_nexts, padding_mask = batch
            mlm_outputs, nsp_outputs, loss, mlm_loss, nsp_loss = model(masked_inputs, segment_labels, masked_labels, is_nexts, padding_mask)
            mlm_acc, nsp_acc = accuracy(mlm_outputs, masked_labels, nsp_outputs, is_nexts)
            total_loss += loss.item() * masked_inputs.size(0)
            total_mlm_acc += mlm_acc.item() * masked_inputs.size(0)
            total_nsp_acc += nsp_acc.item() * masked_inputs.size(0)
            total_samples += masked_inputs.size(0)
        print(f"Test Loss: {total_loss / total_samples:.4f}, MLM Acc: {total_mlm_acc / total_samples:.4f}, NSP Acc: {total_nsp_acc / total_samples:.4f}")
        summary_writer.add_scalars("Test", {"Loss": total_loss / total_samples, "MLM Acc": total_mlm_acc / total_samples, "NSP Acc": total_nsp_acc / total_samples})

# def accuracy(mlm_outputs, masked_labels, nsp_outputs, is_nexts):
#     """
#     计算mlm精度和nsp精度
#     """
#     mlm_acc = (mlm_outputs.argmax(dim=-1) == masked_labels).float().mean()
#     nsp_acc = (nsp_outputs.argmax(dim=-1) == is_nexts).float().mean()
#     return mlm_acc, nsp_acc

def accuracy(mlm_logits, mlm_labels, nsp_logits, nsp_label, PAD_IDX=0):
    """
    :param mlm_logits:  [batch_size, src_len,src_vocab_size]
    :param mlm_labels:  [batch_size, src_len]
    :param nsp_logits:  [batch_size,2]
    :param nsp_label:  [batch_size]
    :param PAD_IDX:
    :return:
    """
    # mlm_pred = mlm_logits.transpose(0, 1).argmax(axis=2).reshape(-1)
    # 将 [src_len,batch_size,src_vocab_size] 转成 [batch_size, src_len,src_vocab_size]
    # mlm_true = mlm_labels.transpose(0, 1).reshape(-1)
    mlm_pred = mlm_logits.argmax(axis=-1).reshape(-1)
    mlm_true = mlm_labels.reshape(-1)
    # 将 [src_len,batch_size] 转成 [batch_size， src_len]
    mlm_acc = mlm_pred.eq(mlm_true)  # 计算预测值与正确值比较的情况，得到预测正确的个数（此时还包括有mask位置）
    mask = torch.logical_not(mlm_true.eq(PAD_IDX))  # 找到真实标签中，mask位置的信息。 mask位置为FALSE，非mask位置为TRUE
    mlm_acc = mlm_acc.logical_and(mask)  # 去掉mlm_acc中mask的部分
    mlm_correct = mlm_acc.sum() #.item()
    mlm_total = mask.sum() #.item()
    mlm_acc = mlm_correct / mlm_total

    nsp_acc = (nsp_logits.argmax(1) == nsp_label).float().mean()
    # nsp_total = len(nsp_label)
    # nsp_acc = float(nsp_correct) / nsp_total
    return mlm_acc, nsp_acc
    # return [mlm_acc, mlm_correct, mlm_total, nsp_acc, nsp_correct, nsp_total]

if __name__ == "__main__":
    params = init_training()
    train(params)