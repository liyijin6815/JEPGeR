"""Qwen3 report embeddings with the original field instructions and pooling."""

from __future__ import annotations

import re

import torch


TEXT_MAX_LENGTH = 2048


FINDINGS_INSTRUCTION = (
    "Encode this Chinese fetal brain MRI finding for image-text alignment. Emphasize observable "
    "neuroanatomy, lesion location, laterality, measurements, signal characteristics, and severity."
)


DIAGNOSIS_INSTRUCTION = (
    "Encode this Chinese fetal brain MRI diagnostic impression for disease-conditioned image "
    "generation. Emphasize diagnosis, abnormal phenotype, differential diagnosis, and certainty; "
    "ignore recommendations."
)


def _last_token_pool(last_hidden_state, attention_mask):
    """按 Qwen3-Embedding 官方方式提取每段文本最后一个有效 token。"""
    import torch

    # 左侧 padding 时最后一位恒为有效 token；右侧 padding 则按实际长度定位。
    if bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item()):
        return last_hidden_state[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    rows = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
    return last_hidden_state[rows, sequence_lengths]


TEXT_DIM = 2560


_AGE = re.compile(
    # 优先吃掉妊娠/胎龄前缀和完整引号，避免留下“妊娠‘’周”。
    r"(?:检查时?\s*|现\s*|当前\s*|临床\s*)?(?:宫内妊娠|妊娠|孕周|胎龄|孕龄|孕)"
    r"\s*[:：=]?\s*(?:约为?|为)?\s*[“‘\"']?\s*\d{1,2}(?:\.\d+)?"
    r"(?:\s*[+＋]\s*[0-6])?\s*[”’\"']?\s*(?:周|[wW])?"
    r"(?:\s*(?:[+＋]\s*)?[0-6]\s*(?:天|[dD]))?\s*(?:孕)?[”’\"']?"
    # “33+5周孕”及裸写33+5同为检查年龄；排除带毫米/厘米单位的测量。
    r"|(?<![\d.])[“‘\"']?(?:1[8-9]|[23]\d|4[0-2])\s*[+＋]\s*[0-6]"
    r"\s*[”’\"']?\s*(?:周|[wW])?\s*(?:孕)?[”’\"']?"
    r"(?!\s*(?:\d|[mMcC][mM]|毫米|厘米))"
)


def clean_text(text: str) -> tuple[str, list[str]]:
    """删除明确的检查胎龄；保留“大小相当于孕28周”等发育比较。"""
    if not isinstance(text, str):
        raise TypeError("临床文本必须为字符串")
    removed: list[str] = []

    def replace(match: re.Match) -> str:
        prefix = text[max(0, match.start() - 16):match.start()]
        # 发育比较有独立医学含义，不能按当前检查胎龄删除。
        if re.search(r"(?:相当于|相当|符合|对应|小于|大于|落后于|超前于|达到|不足)\s*$", prefix):
            return match.group(0)
        removed.append(match.group(0))
        return ""

    cleaned = _AGE.sub(replace, text)
    if removed:
        cleaned = re.sub(r"[，,；;]\s*([，,；;])", r"\1", cleaned)
        cleaned = re.sub(r"^[\s，,；;：:。]+|[\s，,；;：:]+$", "", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned, removed


class QwenTextEncoder:
    """训练缓存与自由文字推理共用同一清洗、指令、池化与归一化流程。"""

    def __init__(self, model_path: str, device: str = "cuda", batch_size: int = 2):
        from transformers import AutoModel, AutoTokenizer
        self.device = device
        self.batch_size = int(batch_size)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, padding_side="left")
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(
            model_path, local_files_only=True, torch_dtype=dtype).to(device).eval()
        self.model.requires_grad_(False)

    def encode(self, texts: list[str], field: str) -> torch.Tensor:
        if field not in ("findings", "diagnosis"):
            raise ValueError(f"未知文本字段: {field}")
        instruction = FINDINGS_INSTRUCTION if field == "findings" else DIAGNOSIS_INSTRUCTION
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            cleaned = [clean_text(t)[0] for t in texts[start:start + self.batch_size]]
            queries = [f"Instruct: {instruction}\nQuery: {text}" for text in cleaned]
            inputs = self.tokenizer(queries, padding=True, truncation=True,
                                    max_length=TEXT_MAX_LENGTH, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                hidden = self.model(**inputs).last_hidden_state
                pooled = _last_token_pool(hidden, inputs["attention_mask"]).float()
                vectors.append(torch.nn.functional.normalize(pooled, dim=-1).cpu())
        output = torch.cat(vectors) if vectors else torch.empty(0, TEXT_DIM)
        if output.shape != (len(texts), TEXT_DIM) or not torch.isfinite(output).all():
            raise ValueError("Qwen 输出维度或数值无效")
        return output

    def encode_pairs(self, findings: list[str], diagnosis: list[str]) -> dict[str, torch.Tensor]:
        if len(findings) != len(diagnosis):
            raise ValueError("所见与诊断数量不同")
        return {"findings": self.encode(findings, "findings"),
                "diagnosis": self.encode(diagnosis, "diagnosis")}
