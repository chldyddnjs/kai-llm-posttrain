"""T4 15GB용 QLoRA 학습 (기본: Gemma 4 E4B-it)

학습 파일:
  - Parquet: messages 컬럼
  - JSONL: {"instruction": "질문", "output": "정답"} 또는 {"messages": [...]}
평가 벤치마크 문항은 학습 데이터에 넣지 말 것.

예시:
  !python train_qlora.py /content/drive/MyDrive/llm_data/gold/sft/mix_sft_v2.parquet \
      --model-id google/gemma-4-E4B-it \
      --max-len 1024 \
      --lr 1.5e-5 \
      --epochs 1 \
      --out /content/drive/MyDrive/kai_lora_exp2
"""
import argparse
import os
import sys

# torch 임포트 전에 설정해야 T4 메모리 단편화/스래싱을 줄임
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import bitsandbytes as bnb_lib
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

DEFAULT_MODEL_ID = "google/gemma-4-E4B-it"
DEFAULT_MAX_LEN = 1024
DEFAULT_OUT = (
    "/content/drive/MyDrive/kai_lora"
    if os.path.isdir("/content/drive/MyDrive")
    else "./kai_lora"
)


def parse_args():
    parser = argparse.ArgumentParser(description="T4 15GB용 QLoRA 학습")
    parser.add_argument("data_path", help="학습 데이터 경로 (.parquet 또는 .jsonl)")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help=f"HF 모델 ID (기본: {DEFAULT_MODEL_ID})")
    parser.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN, help=f"최대 토큰 길이 (기본: {DEFAULT_MAX_LEN})")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"어댑터/체크포인트 저장 경로 (기본: {DEFAULT_OUT})")
    parser.add_argument("--lr", type=float, default=1.5e-5, help="학습률 (기본: 1.5e-5)")
    parser.add_argument("--epochs", type=float, default=1, help="학습 에폭 수 (기본: 1)")
    return parser.parse_args()


def main():
    cli = parse_args()
    print(f"[설정] model={cli.model_id} | max_len={cli.max_len} | lr={cli.lr} | epochs={cli.epochs} | out={cli.out}")

    token = os.environ.get("HF_TOKEN")
    tok = AutoTokenizer.from_pretrained(cli.model_id, token=token)

    def ids(messages, gen):
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=gen, enable_thinking=False
        )
        return tok(text, add_special_tokens=False)["input_ids"]

    def encode(ex):
        if "messages" in ex and ex["messages"]:
            msgs = ex["messages"]
            prompt_msgs = msgs[:-1]
            full_msgs = msgs
        else:
            prompt_msgs = [{"role": "user", "content": ex["instruction"]}]
            full_msgs = prompt_msgs + [{"role": "assistant", "content": ex["output"]}]

        prompt = ids(prompt_msgs, True)
        full = ids(full_msgs, False)
        same = full[:len(prompt)] == prompt
        labels = [-100] * len(prompt) + full[len(prompt):] if same else []
        return {"input_ids": full, "labels": labels}

    fmt = "parquet" if cli.data_path.endswith(".parquet") else "json"
    raw = load_dataset(fmt, data_files=cli.data_path, split="train")

    data = raw.map(encode, remove_columns=raw.column_names)
    data = data.filter(lambda x: 0 < len(x["labels"]) <= cli.max_len)
    print(f"학습 샘플 {len(data)}/{len(raw)}")
    if not len(data):
        sys.exit("남은 샘플이 없음: 길이(--max-len) 또는 채팅 템플릿 확인")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        cli.model_id,
        token=token,
        quantization_config=bnb,
        dtype=torch.float16,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    target_names = ("q_proj", "k_proj", "v_proj", "o_proj")
    target_modules = [
        name
        for name, mod in model.named_modules()
        if "vision" not in name
        and "audio" not in name
        and isinstance(mod, (torch.nn.Linear, bnb_lib.nn.Linear4bit))
        and any(f".{t}" in name for t in target_names)
    ]
    print(f"LoRA 타깃 모듈 {len(target_modules)}개 (예시: {target_modules[:2]})")
    if not target_modules:
        sys.exit("LoRA 타깃 모듈을 찾지 못했습니다.")

    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        ),
    )
    model.print_trainable_parameters()

    def collate(batch):  # 배치 크기 1
        return {k: torch.tensor([batch[0][k]]) for k in ["input_ids", "labels"]}

    train_args = TrainingArguments(
        output_dir=cli.out,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=cli.epochs,
        learning_rate=cli.lr,
        fp16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        logging_steps=10,
        save_steps=50,
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = Trainer(model=model, args=train_args, train_dataset=data, data_collator=collate)
    resume = os.path.isdir(cli.out) and any(d.startswith("checkpoint-") for d in os.listdir(cli.out))
    trainer.train(resume_from_checkpoint=resume or None)
    model.save_pretrained(cli.out)
    print("어댑터 저장:", cli.out)


if __name__ == "__main__":
    main()