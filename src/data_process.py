# data_process.py
# 使用方式：
#   python data_process.py \
#       --train_path data/medical.train \
#       --dev_path data/medical.dev \
#       --test_path data/medical.test \
#       --out_dir data/sft

import os
import json
import argparse
from typing import List, Dict

from utils_ner import read_bio_file, build_text_and_entities, build_prompt, entities_to_json


def process_split(bio_path: str, out_path: str):
    samples = read_bio_file(bio_path)
    print(f"[data_process] {bio_path}: loaded {len(samples)} sentences")

    with open(out_path, "w", encoding="utf-8") as fout:
        for sample in samples:
            text, words, word_entities = build_text_and_entities(sample)
            prompt = build_prompt(text)
            answer_json = entities_to_json(word_entities)

            # 训练用完整文本（指令 + 答案）
            train_text = prompt + answer_json

            item = {
                "input": prompt,
                "output": answer_json,
                "text": train_text,
            }
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[data_process] wrote SFT file to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--dev_path", type=str, required=True)
    parser.add_argument("--test_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="data/sft")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    process_split(
        args.train_path, os.path.join(args.out_dir, "train_sft.jsonl")
    )
    process_split(
        args.dev_path, os.path.join(args.out_dir, "dev_sft.jsonl")
    )
    process_split(
        args.test_path, os.path.join(args.out_dir, "test_sft.jsonl")
    )


if __name__ == "__main__":
    main()
