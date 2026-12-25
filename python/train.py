"""Step 3: fine-tune the model on app actions.

Real run (needs a GPU and a Hugging Face login that accepted the Gemma licence):
    python train.py --output my-model
"""
import argparse

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from common import load_samples, to_prompt_completion


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="google/functiongemma-270m-it")
    p.add_argument("--data", help="local .jsonl; default downloads google/mobile-actions")
    p.add_argument("--output", default="my-model")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    a = p.parse_args()

    if a.data:
        path = a.data
    else:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download("google/mobile-actions", "dataset.jsonl", repo_type="dataset")

    tok = AutoTokenizer.from_pretrained(a.model)
    samples = load_samples(path)
    split = lambda name: Dataset.from_list(
        [to_prompt_completion(s, tok) for s in samples if s["metadata"] == name]
    )
    train, evaluation = split("train"), split("eval")
    longest = max(len(tok(r["prompt"] + r["completion"]).input_ids) for r in train)
    print(f"train={len(train)} eval={len(evaluation)} longest={longest} tokens")

    gpu = torch.cuda.is_available()
    bf16 = gpu and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16 if bf16 else torch.float32, attn_implementation="eager"
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=train,
        eval_dataset=evaluation,
        args=SFTConfig(
            output_dir=a.output + "-checkpoints",
            num_train_epochs=a.epochs,
            per_device_train_batch_size=a.batch_size,
            gradient_accumulation_steps=a.grad_accum,
            learning_rate=a.lr,
            lr_scheduler_type="cosine",
            warmup_steps=0.1,  # below 1 means a share of all steps
            max_length=longest + 100,
            completion_only_loss=True,  # learn the reply, not the prompt
            gradient_checkpointing=gpu,
            bf16=bf16,
            use_cpu=not gpu,
            logging_steps=50,
            eval_strategy="steps",
            eval_steps=0.25,
            save_strategy="no",
            report_to="none",
        ),
    )
    trainer.train()
    trainer.save_model(a.output)
    tok.save_pretrained(a.output)
    print(f"Saved {a.output}")


if __name__ == "__main__":
    main()
