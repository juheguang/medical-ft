# predict_eval.py
# 示例：
#   python predict_eval.py \
#       --base_model Qwen/Qwen2.5-7B-Instruct \
#       --adapter_path outputs/qwen2_5_7b_ner_lora \
#       --test_bio_path data/medical.test

import argparse
import json
from collections import defaultdict
from typing import List, Dict, Tuple, Set

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

from utils_ner import (
    read_bio_file,
    build_text_and_entities,
    build_prompt,
)


def load_peft_model(adapter_path: str, base_model_name = "/root/autodl-tmp/codebase/models/Qwen2.5-7B-Instruct"):
    # if use_qlora:
    #     bnb_config = BitsAndBytesConfig(
    #         load_in_4bit=True,
    #         bnb_4bit_use_double_quant=True,
    #         bnb_4bit_quant_type="nf4",
    #         bnb_4bit_compute_dtype=torch.bfloat16,
    #     )
    #     base_model = AutoModelForCausalLM.from_pretrained(
    #         base_model_name,
    #         quantization_config=bnb_config,
    #         device_map="auto",
    #     )
    # else:
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=dtype,
        device_map="auto",
    )

    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    model.config.use_cache = True
    return model


def parse_prediction(text: str) -> List[Dict]:
    """
    从模型生成的文本中抽取第一个 JSON 数组并解析。
    如果失败，返回空列表。
    """
    try:
        start = text.index("[")
        end = text.rindex("]")
        json_str = text[start : end + 1]
        data = json.loads(json_str)
        if isinstance(data, list):
            # 保证字段存在
            normed = []
            for item in data:
                try:
                    entity = str(item["entity"])
                    ent_type = str(item["type"])
                    sw = int(item["start_word"])
                    ew = int(item["end_word"])
                    normed.append(
                        {
                            "entity": entity,
                            "type": ent_type,
                            "start_word": sw,
                            "end_word": ew,
                        }
                    )
                except Exception:
                    continue
            return normed
    except Exception:
        return []
    return []


def spans_to_set(
    entities: List[Dict],
) -> Tuple[Set[Tuple[str, int, int]], Dict[str, Set[Tuple[int, int]]]]:
    """
    把实体列表转成：
    - overall_set: {(type, s, e), ...}
    - by_type: type -> {(s, e), ...}
    """
    overall = set()
    by_type = defaultdict(set)
    for e in entities:
        t = e["type"]
        s = int(e["start_word"])
        w = int(e["end_word"])
        overall.add((t, s, w))
        by_type[t].add((s, w))
    return overall, by_type


def f1_from_counts(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return p, r, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base_model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        default="outputs/qwen2_5_7b_ner_lora",
    )
    parser.add_argument(
        "--test_bio_path",
        type=str,
        default="data/medical.test",
    )
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    # 1. 加载 tokenizer & 模型
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_path, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_peft_model(
        args.adapter_path
    )

    device = next(model.parameters()).device

    # 2. 读取 test BIO 数据，获得 gold 词级实体
    samples = read_bio_file(args.test_bio_path)
    print(f"[eval] loaded {len(samples)} test sentences")

    gold_all: List[List[Dict]] = []
    texts: List[str] = []

    for s in samples:
        text, words, word_entities = build_text_and_entities(s)
        texts.append(text)
        gold_all.append(word_entities)

    # 3. 推理 & 解析预测
    pred_all: List[List[Dict]] = []

    for i, text in enumerate(texts):
        prompt = build_prompt(text)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=0.0,
                pad_token_id=tokenizer.eos_token_id,
            )

        gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

        entities = parse_prediction(gen_text)
        pred_all.append(entities)

        if (i + 1) % 20 == 0 or i == len(texts) - 1:
            print(f"[eval] decoded {i+1}/{len(texts)} sentences")

    # 4. 计算 F1（词级span）
    # overall
    gold_overall_set = set()
    pred_overall_set = set()

    # per-type
    types = set()
    gold_by_type = defaultdict(set)
    pred_by_type = defaultdict(set)

    for gold_ents, pred_ents in zip(gold_all, pred_all):
        g_all, g_by_type = spans_to_set(gold_ents)
        p_all, p_by_type = spans_to_set(pred_ents)

        gold_overall_set |= g_all
        pred_overall_set |= p_all

        for t, spans in g_by_type.items():
            types.add(t)
            gold_by_type[t] |= spans
        for t, spans in p_by_type.items():
            types.add(t)
            pred_by_type[t] |= spans

    # overall
    tp_overall = len(gold_overall_set & pred_overall_set)
    fp_overall = len(pred_overall_set - gold_overall_set)
    fn_overall = len(gold_overall_set - pred_overall_set)

    p_all, r_all, f1_all = f1_from_counts(tp_overall, fp_overall, fn_overall)

    print("\n========== Overall word-level F1 ==========")
    print(f"Precision: {p_all:.4f}")
    print(f"Recall   : {r_all:.4f}")
    print(f"F1       : {f1_all:.4f}")

    # per-type
    print("\n========== F1 by entity type ==========")
    f1_list = []
    for t in sorted(types):
        g_set = gold_by_type[t]
        p_set = pred_by_type[t]
        tp = len(g_set & p_set)
        fp = len(p_set - g_set)
        fn = len(g_set - p_set)
        p, r, f1 = f1_from_counts(tp, fp, fn)
        f1_list.append(f1)
        print(f"[{t}] P={p:.4f}  R={r:.4f}  F1={f1:.4f}  (TP={tp}, FP={fp}, FN={fn})")

    if f1_list:
        macro_f1 = sum(f1_list) / len(f1_list)
        print(f"\nMacro-F1 (avg over types): {macro_f1:.4f}")


if __name__ == "__main__":
    main()
