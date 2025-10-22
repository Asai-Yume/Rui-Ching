import os
import asyncio
import torch
import re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# Optional: quiet tokenizer parallelism warning
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# One-time model/pipeline holders (lazy-loaded)
_tokenizer = None
_model = None
_pipe = None

# Small model runs fast on 4090; you can try "google/flan-t5-base" for better quality (slower)
_MODEL_NAME = "google/flan-t5-small"

# prompt for the AI model
PROMPT_TMPL = (
    "任务：从用户消息中抽取一个最合适的“尾部短语”，用来接“在哪”。\n"
    "规则：\n"
    "1) 倾向名词或“X的Y”中的Y；\n"
    "2) 删除口语语气词（啊呀呢吧嘛么啦等）和标点；\n"
    "3) 若结尾为自定义表情 :name:，原样返回 :name:；\n"
    "4) 中文尽量2~4字；英文输出最后一个有意义的单词；\n"
    "5) 只输出短语，不要解释。\n"
    "\n"
    "【示例】\n"
    "输入：高级bot\n"
    "输出：高级\n"
    "输入：王睿的鸡儿\n"
    "输出：鸡儿\n"
    "输入：很高级的bot啊\n"
    "输出：高级\n"
    "输入：这也太离谱了啊\n"
    "输出：离谱\n"
    "输入：最后是 :jimi:\n"
    "输出：:jimi:\n"
    "\n"
    "用户消息：{text}\n"
    "短语："
)

CJK = r"\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff"
EMOJI_CUSTOM_ANY_RE   = re.compile(r"<a?:([A-Za-z0-9_~\-]+):(\d+)>")
EMOJI_SHORTCODE_ANY_RE = re.compile(r":([A-Za-z0-9_~\-]+):")
SHORTCODE_RE = re.compile(r":([A-Za-z0-9_~\-]+):")

def _last_emoji_as_shortcode(text: str) -> str | None:
    """Return ':{name}:' for the last emoji (custom tag or shortcode) if any."""
    last_name = None
    # Prefer the latest custom tag occurrence
    for m in EMOJI_CUSTOM_ANY_RE.finditer(text):
        last_name = m.group(1)
    if last_name:
        return f":{last_name}:"
    # Otherwise, latest shortcode
    for m in EMOJI_SHORTCODE_ANY_RE.finditer(text):
        last_name = m.group(1)
    if last_name:
        return f":{last_name}:"
    return None

def _post_sanitize(model_out: str, original: str) -> str:
    """
    1) If model_out or original has a custom emoji tag or shortcode, return :name:
    2) Else prefer a clean 2–4 char CJK tail (X的Y → Y; strip particles/punct)
    3) Else last ASCII word as final fallback.
    """
    s = (model_out or "").strip().replace("\n", " ")
    o = (original or "").strip()

    # --- 1) Emoji preference (model_out first, then original) ---
    emo = _last_emoji_as_shortcode(s)
    if not emo:
        emo = _last_emoji_as_shortcode(o)
    if emo:
        return emo  # render_token_for_send() will turn :name: into <:name:ID> if exists in guild

    # --- 2) CJK tail from model_out if possible ---
    runs = re.findall(rf"[{CJK}]+", s)
    if runs:
        tail = runs[-1]
        if len(tail) >= 2:
            return tail[-4:]

    # Robust fallback from original text:
    # trim trailing punctuation/spaces
    t = re.sub(r"[，。！？、,.!?…~～：:；;（）()\[\]{}《》<> ]+$", "", o)
    # prefer X的Y → Y
    if "的" in t:
        t = t.rsplit("的", 1)[-1]
    # strip trailing fillers
    t = re.sub(rf"[{CJK}]*[啊呀呢吧嘛么啦喔哦]+$", "", t)
    # final CJK run
    tail_runs = re.findall(rf"[{CJK}]+", t)
    if tail_runs:
        tail = tail_runs[-1]
        if len(tail) >= 2:
            return tail[-4:]
        return tail  # single char if that's all we have

    # --- 3) ASCII last word fallback ---
    words = re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", s or o)
    return words[-1] if words else (s or o)[-2:]

def _load_pipeline():
    """
    Lazy-load the tokenizer/model on CUDA in FP16 and create a text2text pipeline.
    """
    global _tokenizer, _model, _pipe
    if _pipe is not None:
        return _pipe

    # Ensure CUDA is available
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA not available. Install CUDA-enabled PyTorch (e.g., cu124 build) and update GPU drivers."
        )

    # Load tokenizer + model (FP16) and move model to GPU
    _tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)
    _model = AutoModelForSeq2SeqLM.from_pretrained(
        _MODEL_NAME,
        torch_dtype=torch.float16
    ).to("cuda")

    # Create pipeline bound to GPU (device=0)
    _pipe = pipeline(
        "text2text-generation",
        model=_model,
        tokenizer=_tokenizer,
        device=0
    )
    return _pipe

def _generate_sync(user_text: str) -> str:
    pipe = _load_pipeline()
    out = pipe(
        PROMPT_TMPL.format(text=user_text),
        max_new_tokens=12,
        num_beams=4,          # small beam for quality; set to 1 for max speed
        do_sample=False,      # deterministic
        clean_up_tokenization_spaces=True,
    )
    raw = out[0]["generated_text"].strip()
    phrase = _post_sanitize(raw, user_text)
    return phrase[:16]

async def extract_phrase(user_text: str) -> str:
    """
    Public async API. Runs HF pipeline off the event loop using a thread executor.
    """
    return await asyncio.to_thread(_generate_sync, user_text)

# Optional: warmup you can call once on startup for faster first response.
async def warmup():
    try:
        _ = await extract_phrase("热启动测试")
    except Exception as e:
        # Surface a clear message if CUDA/model load fails
        raise RuntimeError(f"Extractor warmup failed: {e}")