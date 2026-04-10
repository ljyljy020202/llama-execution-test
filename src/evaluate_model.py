import argparse
import json
import os
from datasets import load_dataset
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from common import calc_binary_metrics, get_row_label, make_prompt, parse_prediction


def load_model(model_name: str, adapter_path: str | None = None, use_4bit: bool = True):
    bnb_config = None
    if use_4bit and torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return tokenizer, model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--test_file", required=True)
    parser.add_argument("--report_file", required=True)
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=4)
    parser.add_argument("--use_4bit", action="store_true")
    args = parser.parse_args()

    ds = load_dataset("json", data_files={"test": args.test_file})["test"]
    if args.max_samples and args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    tokenizer, model = load_model(args.model_name, args.adapter_path, args.use_4bit)

    y_true, y_pred, rows = [], [], []

    for row in ds:
        instruction = row.get("instruction", "")
        user_input = row.get("input", "")
        label = get_row_label(row)
        prompt = make_prompt(instruction, user_input)

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=0.0,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        pred = parse_prediction(generated)

        y_true.append(label)
        y_pred.append(pred)

        rows.append(
            {
                "sample_id": row.get("sample_id"),
                "sample_type": row.get("sample_type"),
                "parent_conversation_id": row.get("parent_conversation_id"),
                "instruction": instruction,
                "input": user_input,
                "label": label,
                "prediction": pred,
                "raw_output": generated.strip(),
                "correct": pred == label,
            }
        )

    metrics = calc_binary_metrics(y_true, y_pred)
    report = {
        "model_name": args.model_name,
        "adapter_path": args.adapter_path,
        "test_file": args.test_file,
        "num_rows": len(rows),
        "metrics": metrics,
        "examples": rows[:20],
    }

    os.makedirs(os.path.dirname(args.report_file), exist_ok=True)
    with open(args.report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(f"Saved report to: {args.report_file}")


if __name__ == "__main__":
    main()
