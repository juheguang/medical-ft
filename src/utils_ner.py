# utils_ner.py
# 一些读数据 / BIO→实体 / 分词 / prompt 构造的工具函数

import json
from dataclasses import dataclass
from typing import List, Dict, Tuple
import jieba


@dataclass
class Sample:
    chars: List[str]
    labels: List[str]


def read_bio_file(path: str) -> List[Sample]:
    """
    读取类似：
    字 标签
    ...
    (空行分句)
    的BIO标注文件
    """
    samples: List[Sample] = []
    chars: List[str] = []
    labels: List[str] = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            # 句子结束
            if not line:
                if chars:
                    samples.append(Sample(chars=chars, labels=labels))
                    chars, labels = [], []
                continue

            parts = line.split()
            if len(parts) == 1:
                token, tag = parts[0], "O"
            else:
                token, tag = parts[0], parts[-1]

            chars.append(token)
            labels.append(tag)

    # 文件末尾最后一句
    if chars:
        samples.append(Sample(chars=chars, labels=labels))

    return samples


def bio_to_char_spans(sample: Sample) -> List[Dict]:
    """
    将BIO序列转成“字级实体span”：
    [{entity, type, start_char, end_char}, ...]
    这里的 start_char / end_char 是按“字索引”（即原始token索引）算的。
    """
    spans: List[Dict] = []
    cur_type = None
    start_idx = None

    def close_entity(end_idx: int):
        nonlocal cur_type, start_idx
        if cur_type is None or start_idx is None:
            return
        entity_text = "".join(sample.chars[start_idx : end_idx + 1])
        spans.append(
            {
                "entity": entity_text,
                "type": cur_type,
                "start_char": start_idx,
                "end_char": end_idx,
            }
        )
        cur_type = None
        start_idx = None

    for i, tag in enumerate(sample.labels):
        if tag == "O" or tag == "":
            if cur_type is not None:
                close_entity(i - 1)
            continue

        if "-" in tag:
            bio, ent_type = tag.split("-", 1)
        else:
            bio, ent_type = "B", tag

        if bio == "B":
            # 关闭之前的实体
            if cur_type is not None:
                close_entity(i - 1)
            cur_type = ent_type
            start_idx = i
        elif bio == "I":
            if cur_type == ent_type:
                # 同一实体内部，继续
                continue
            else:
                # 非法BIO，按B处理
                if cur_type is not None:
                    close_entity(i - 1)
                cur_type = ent_type
                start_idx = i

    # 句尾如果还挂着实体
    if cur_type is not None and start_idx is not None:
        close_entity(len(sample.labels) - 1)

    return spans


def get_words_and_spans(text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
    """
    对句子做分词，返回：
    - words: 词列表
    - spans: 每个词对应的“字索引范围”（start_char, end_char）
    注意：这里假设原数据基本是按“字”切分的，因此
    text 的索引可以近似看成字索引。
    """
    words: List[str] = []
    spans: List[Tuple[int, int]] = []
    idx = 0  # 当前走到的“字索引”

    for w in jieba.cut(text, cut_all=False):
        if not w:
            continue
        start = idx
        end = idx + len(w) - 1
        words.append(w)
        spans.append((start, end))
        idx += len(w)

    return words, spans


def char_spans_to_word_spans(
    char_spans: List[Dict], word_spans: List[Tuple[int, int]]
) -> List[Dict]:
    """
    char级实体span -> 词级span
    返回 [{entity, type, start_word, end_word}, ...]
    """
    word_level_entities: List[Dict] = []

    for span in char_spans:
        e_start = span["start_char"]
        e_end = span["end_char"]
        ent_type = span["type"]
        ent_text = span["entity"]

        # 找到所有和实体span有交集的词索引
        idxs = []
        for wi, (w_start, w_end) in enumerate(word_spans):
            if not (w_end < e_start or w_start > e_end):
                idxs.append(wi)

        if not idxs:
            # 理论上不应该发生，直接跳过
            continue

        start_word = min(idxs)
        end_word = max(idxs)

        word_level_entities.append(
            {
                "entity": ent_text,
                "type": ent_type,
                "start_word": start_word,
                "end_word": end_word,
            }
        )

    return word_level_entities


def build_text_and_entities(sample: Sample):
    """
    综合调用：
    - 拼句子
    - BIO -> char级实体
    - 分词 -> 词级span
    - 映射成 词级实体
    """
    text = "".join(sample.chars)
    char_spans = bio_to_char_spans(sample)
    words, word_spans = get_words_and_spans(text)
    word_entities = char_spans_to_word_spans(char_spans, word_spans)
    return text, words, word_entities


def build_prompt(text: str) -> str:
    """
    构造训练/推理用的指令 prompt
    """
    prompt = (
        "请对下面的中文医疗文本进行中医药命名实体识别，"
        "抽取所有实体，并以JSON数组的形式输出。"
        "每个元素包含：entity, type, start_word, end_word（词索引从0开始）。\n"
        f"文本：{text}\n"
        "答案："
    )
    return prompt


def entities_to_json(entities: List[Dict]) -> str:
    """
    把实体列表转成 JSON 字符串（保持中文不转义）
    """
    return json.dumps(entities, ensure_ascii=False)
