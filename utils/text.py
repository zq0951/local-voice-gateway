import re
from typing import List

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
_BLOCK_FORMULA_RE = re.compile(r"\$\$[\s\S]*?\$\$")
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_TABLE_RULE_RE = re.compile(r"^[ \t]*\|?[ \t]*:?-{2,}:?[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*)+\|?[ \t]*$", re.MULTILINE)
_QUOTE_HEADING_RE = re.compile(r"^[ \t]{0,3}(?:#{1,6}|>|(?:[-*+]|\d{1,2}[.)]))[ \t]+", re.MULTILINE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;…])")
_SOFT_BREAK_RE = re.compile(r"[，,、：:\u2014\-—\s]")


def simple_t2s(text):
    """极其轻量级的常见繁简转换，用于处理 STT 偶发的繁体输出"""
    mapping = {
        '閉': '闭', '嘴': '嘴', '說': '说', '別': '别', '講': '讲',
        '停': '停', '止': '止', '安': '安', '靜': '静', '為': '为',
        '聽': '听', '開': '开', '關': '关', '燈': '灯', '溫': '温',
        '氣': '气', '天': '天', '預': '预', '報': '报', '啟': '启',
        '處': '处', '理': '理', '現': '现', '場': '场', '機': '机'
    }
    for t_char, s_char in mapping.items():
        text = text.replace(t_char, s_char)
    return text


def filter_symbols(text):
    """清洗文本，剔除思维链、Markdown 代码块/表格及不适合 TTS 发音的特殊符号"""
    if not text:
        return ""

    # 1. 移除思维链标签及其内容
    tags = ["think", "thinking", "reasoning",
            "thought", "REASONING_SCRATCHPAD"]
    for tag in tags:
        text = re.sub(rf'<{tag}>.*?</{tag}>', '', text,
                      flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(rf'</?{tag}>', '', text, flags=re.IGNORECASE)

    # 2. Markdown 块/图片/链接清洗（代码块替换为“代码略”，表格分隔线/块级公式移除）
    text = _CODE_BLOCK_RE.sub(' 代码略，', text)
    text = _BLOCK_FORMULA_RE.sub('', text)
    text = _IMAGE_RE.sub('', text)
    text = _LINK_RE.sub(r'\1', text)
    text = _INLINE_CODE_RE.sub(r'\1', text)
    text = _TABLE_RULE_RE.sub('', text)
    text = _QUOTE_HEADING_RE.sub('', text)

    # 3. 先移除 Markdown 装饰符，避免 '**' 等被误当成乘号口语化
    text = text.replace('**', '')
    text = text.replace('__', '')
    text = text.replace('~~', '')
    text = re.sub(r'^[-\*\#]\s*', '', text, flags=re.MULTILINE)

    # 4. 符号口语化预处理 (算术运算符仅在数字表达式中朗读，避免英文连字符/路径误读)
    symbol_map = {
        '℃': '度',
        '~': '到',
        '～': '到',
        '%': '百分之',
        ':': '：',
        '>': '大于',
        '<': '小于',
    }
    for k, v in symbol_map.items():
        text = text.replace(k, v)

    _math_words = {'+': '加', '-': '减', '*': '乘', '/': '除以', '=': '等于'}
    text = re.sub(
        r'(?<=\d)\s*([+\-*/=])\s*(?=\d)',
        lambda m: _math_words[m.group(1)],
        text,
    )
    # 非算术位置的连字符与路径分隔符转为空格，避免念成“减/除”或粘连词干
    text = re.sub(r'[-/\\]+', ' ', text)

    # 5. 移除注释风格的括号内容
    text = re.sub(
        r'[\(\uff08](思考|动作|笑|哭|叹气|语气|暂停|停顿|背景音).*?[\uff09\)]', '', text)
    text = text.replace('(', '').replace(')', '').replace(
        '（', '').replace('）', '')

    # 6. 保留核心标点及中英文数字与空格（句间空格保留供英文断句）
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9，。！？.,!?\s]', '', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)

    text = text.strip()
    if not text:
        return ""

    # 7. 强力 EOS 注入，防止无终止标点导致的杂音
    if not re.search(r'[，。！？.,!?]$', text):
        text += "。"

    weak_to_strong = {
        '，': '。',
        ',': '。',
        '：': '。',
        ':': '。',
        '；': '。',
        ';': '。'
    }
    if text[-1] in weak_to_strong:
        text = text[:-1] + weak_to_strong[text[-1]]

    return text


def _hard_split(piece: str, max_chars: int) -> List[str]:
    out: List[str] = []
    rest = piece
    while len(rest) > max_chars:
        window = rest[:max_chars]
        cut = None
        for m in _SOFT_BREAK_RE.finditer(window):
            cut = m.end()
        if cut is None or cut < max_chars // 3:
            cut = max_chars
        chunk = rest[:cut].strip()
        if chunk:
            out.append(chunk)
        rest = rest[cut:].strip()
    if rest:
        out.append(rest)
    return out


def split_sentences(text: str, max_chars: int = 80) -> List[str]:
    """清洗并按句切分文本（单句超长按就近标点硬切），供本地音箱“按句滴灌”秒响播放。"""
    cleaned = filter_symbols(text)
    if not cleaned:
        return []

    sentences: List[str] = []
    for raw in _SENTENCE_SPLIT_RE.split(cleaned):
        for line in raw.splitlines():
            piece = line.strip()
            if not piece:
                continue
            if not any(ch.isalnum() for ch in piece):
                continue
            for chunk in _hard_split(piece, max_chars):
                if any(ch.isalnum() for ch in chunk):
                    sentences.append(chunk)
    return sentences
