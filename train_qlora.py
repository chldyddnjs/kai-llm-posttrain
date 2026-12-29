"""T4 15GB용 QLoRA 학습 (기본: Gemma 4 12B)

학습 파일(JSONL) 한 줄: {"instruction": "질문", "output": "정답"}
평가 벤치마크 문항은 학습 데이터에 넣지 말 것.

  !python train_qlora.py train.jsonl
"""
import os, sys
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments)

MODEL_ID = "google/gemma-4-E4B-it"
MAX_LEN = 1024      # OOM이면 768 → 512
OUT = "/content/drive/MyDrive/kai_lora" if os.path.isdir("/content/drive/MyDrive") else "./kai_lora"


def main():
    if len(sys.argv) < 2:
        sys.exit("사용법: python train_qlora.py train.jsonl")
    token = os.environ.get("HF_TOKEN")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, token=token)

    def ids(messages, gen):
        text = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=gen, enable_thinking=False)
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

    data_path = sys.argv[1]
    fmt = "parquet" if data_path.endswith(".parquet") else "json"
    raw = load_dataset(fmt, data_files=data_path, split="train")

    data = raw.map(encode, remove_columns=raw.column_names)
    data = data.filter(lambda x: 0 < len(x["labels"]) <= MAX_LEN)
    print(f"학습 샘플 {len(data)}/{len(raw)}")
    if not len(data):
        sys.exit("남은 샘플이 없음: 길이(MAX_LEN) 또는 채팅 템플릿 확인")

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        token=token,
        quantization_config=bnb,
        torch_dtype=torch.float16,
        device_map={"": 0},
    )
    # 기존: model = prepare_model_for_kbit_training(model)  <-- 삭제!
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    import bitsandbytes as bnb_lib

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

    def collate(batch):     # 배치 크기 1
        return {k: torch.tensor([batch[0][k]]) for k in ["input_ids", "labels"]}

    args = TrainingArguments(
        output_dir=OUT, per_device_train_batch_size=1, gradient_accumulation_steps=8,
        num_train_epochs=1, learning_rate=1e-4, fp16=True, gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        logging_steps=10, save_steps=50, save_total_limit=2,
        remove_unused_columns=False, report_to="none")

    trainer = Trainer(model=model, args=args, train_dataset=data, data_collator=collate)
    resume = os.path.isdir(OUT) and any(d.startswith("checkpoint-") for d in os.listdir(OUT))
    trainer.train(resume_from_checkpoint=resume or None)
    model.save_pretrained(OUT)
    print("어댑터 저장:", OUT)


if __name__ == "__main__":
    main()
