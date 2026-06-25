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

from train import parse_args, accuracy
from data.dataset import get_tokenizer

def decode(masked_inputs, masked_labels, tokenizer):
    # decoded = tokenizer.decode(masked_inputs) #.tolist())
    # print("masked:", decoded)
    # decoded_labels = tokenizer.decode(masked_labels) #.tolist())
    # print("labels:", decoded_labels)
    PAD_IDX = 0
    SEP_IDX = 102

    orig_sentence = ""
    for i, (input_idx, label) in enumerate(zip(masked_inputs, masked_labels)):
        if label == PAD_IDX:
            orig_sentence += tokenizer.decode([input_idx]) #[0]
        elif label == SEP_IDX:
            orig_sentence += " <SEP> "
        else:
            true_char = tokenizer.decode([label]) #[0]
            orig_sentence += f" [{true_char}] "
    return orig_sentence

def print_pred_results():
    args = parse_args()

    vocab_size = get_tokenizer().vocab_size
    test_dataloader = get_dataloader("test", batch_size=1)

    model = Bert(num_layers=args.n_layers, embed_dim=args.hidden, num_heads=args.attn_heads, max_len=args.seq_len, vocab_size=vocab_size)
    model = model.to(args.device)
    print(model)

    # 统计参数数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total参数数量: {total_params / 1e6:.2f}M")

    model_postfix = f"L{args.n_layers}_H{args.hidden}_A{args.attn_heads}"
    checkpoint_path = os.path.join(args.output_path, f"model_{model_postfix}.pth")
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint["state_dict"])
        last_epoch = checkpoint["last_epoch"]
    else:
        last_epoch = -1

    tokenizer = get_tokenizer()

    model.eval()
    with torch.no_grad():
        total_loss = 0.0
        total_mlm_acc = 0.0
        total_nsp_acc = 0.0
        total_samples = 0
        for idx, batch in enumerate(test_dataloader):
            batch = (t.to(args.device) for t in batch)
            masked_inputs, masked_labels, segment_labels, is_nexts, padding_mask = batch
            mlm_outputs, nsp_outputs, loss, mlm_loss, nsp_loss = model(masked_inputs, segment_labels, masked_labels, is_nexts, padding_mask)
            mlm_acc, nsp_acc = accuracy(mlm_outputs, masked_labels, nsp_outputs, is_nexts)
            total_loss += loss.item() * masked_inputs.size(0)
            total_mlm_acc += mlm_acc.item() * masked_inputs.size(0)
            total_nsp_acc += nsp_acc.item() * masked_inputs.size(0)
            total_samples += masked_inputs.size(0)

            orig_sentence = decode(masked_inputs[0][1:-1], masked_labels[0][1:-1], tokenizer)
            mlm_pred = mlm_outputs.argmax(axis=-1).reshape(-1)
            mlm_pred = mlm_pred & masked_labels[0]
            pred_sentence = decode(masked_inputs[0][1:-1], mlm_pred[1:-1], tokenizer)
            print("")
            print("<------------------------ orig sentenct --------------------------")
            print(orig_sentence)
            print("<------------------------ pred sentenct --------------------------")
            print(pred_sentence)

            if idx > 50:
                break
        print(f"Test Loss: {total_loss / total_samples:.4f}, MLM Acc: {total_mlm_acc / total_samples:.4f}, NSP Acc: {total_nsp_acc / total_samples:.4f}")

if __name__ == "__main__":
    print_pred_results()