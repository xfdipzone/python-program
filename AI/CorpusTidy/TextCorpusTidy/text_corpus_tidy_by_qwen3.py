# coding=utf-8
import os
import re
import gc
import json
import torch

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

"""
自动优化章节结构、生成章节标题，并统一整理为 Markdown 格式
使用本地大语言模型（Qwen/Qwen3-4B-Instruct-2507）实现

模型：
https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507

dependency packages
优化安装（分三个单元格运行，安装完之后重启一次会话）
!pip install transformers==4.48.3 huggingface_hub==0.28.1 accelerate==1.3.0 bitsandbytes==0.45.0 llama-index-core llama-index-embeddings-huggingface llama-index-llms-huggingface llama-index-readers-file --quiet 2>/dev/null
!pip install git+https://github.com/huggingface/transformers.git huggingface_hub>=1.0 --upgrade --quiet 2>/dev/null
!pip install -U bitsandbytes --quiet
"""
# ============================================================
# 1. 基本配置
# ============================================================

# 文本输出目录
OUTPUT_DIR = "./data/output"

# 创建文本输出目录
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 输入 TXT 文件
INPUT_FILE = "./data/input/侠女.txt"

# 输出 Markdown 文件
OUTPUT_FILE = os.path.join(OUTPUT_DIR, '侠女.md')

# 章节划分参数
# 每次提供给模型分析的段落数量
WINDOW_SIZE = 40

# 相邻分析窗口重叠的段落数量
WINDOW_OVERLAP = 8

# 每个段落提供给模型分析的最大字符数
MAX_UNIT_CHARS = 220

# 生成章节标题时，最多使用的内容字符数
MAX_CHAPTER_CHARS = 12000

# 模型单次调用允许的最大输入 Token 数量（包含系统提示词、任务指令和正文）
# Qwen/Qwen3-4B-Instruct-2507 最大为 262144，越大越占用 GPU RAM
MAX_INPUT_TOKENS = 16384

# 模型生成参数
MAX_NEW_TOKENS = 512
TITLE_MAX_NEW_TOKENS = 128
TEMPERATURE = 0.3

# 是否将文件名作为小说标题
# True：使用文件名作为标题
# False：使用下面的 CUSTOM_TITLE
USE_FILENAME_AS_TITLE = True

CUSTOM_TITLE = "未命名小说"

# 是否打印每章的正文预览
SHOW_CHAPTER_PREVIEW = False


# ============================================================
# 2. 检查文件
# ============================================================

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(f"找不到文件：{INPUT_FILE}")

output_dir = os.path.dirname(OUTPUT_FILE)

if output_dir:
    os.makedirs(output_dir, exist_ok=True)


# ============================================================
# 3. 读取 TXT
# ============================================================

def read_text_file(path):
    encodings = [
        "utf-8-sig",
        "utf-8",
        "gb18030",
        "big5"
    ]

    for encoding in encodings:
        try:
            with open(path, "r", encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue

    raise ValueError("无法识别 TXT 编码，请检查文件编码。")


original_text = read_text_file(INPUT_FILE)

# 统一换行符
original_text = original_text.replace("\r\n", "\n")
original_text = original_text.replace("\r", "\n")

# 统一处理中文文本空白
def normalize_text(text):
    return (
        text
        .expandtabs(4)
        .replace('\u3000', ' ')
    )


original_text = normalize_text(original_text)

print("=" * 60)
print("TXT 读取成功")
print("=" * 60)

print("文件:", INPUT_FILE)
print("字符数量:", len(original_text))


# ============================================================
# 4. 小说标题
# ============================================================

if USE_FILENAME_AS_TITLE:
    novel_title = Path(INPUT_FILE).stem
else:
    novel_title = CUSTOM_TITLE

print("小说标题:", novel_title)


# ============================================================
# 5. 删除原文中的旧章节标识
# ============================================================

def is_old_chapter_marker(line):
    """
    识别独立一行的旧章节编号。

    支持：

    （一）
    （二）
    (一)
    （十）
    （二十五）
    1
    2
    100

    以及：

    第一章
    第二章
    第十章
    """

    line = line.strip()

    if not line:
        return False

    chinese_numbers = (
        "零〇一二两三四五六七八九十百千万"
    )

    # 中文括号编号
    pattern_chinese = (
        rf"^[（(]\s*[{chinese_numbers}]+\s*[）)]$"
    )

    # 阿拉伯数字编号
    pattern_number = r"^\d{1,4}$"

    # 第一章、第二章等
    pattern_chapter = (
        rf"^第[{chinese_numbers}0-9]+章$"
    )

    if re.fullmatch(pattern_chinese, line):
        return True

    if re.fullmatch(pattern_number, line):
        return True

    if re.fullmatch(pattern_chapter, line):
        return True

    return False


def remove_old_chapter_markers(text):
    lines = text.split("\n")
    cleaned_lines = []
    removed_count = 0

    for line in lines:
        if is_old_chapter_marker(line):
            removed_count += 1
            continue

        cleaned_lines.append(line)

    cleaned_text = "\n".join(cleaned_lines)

    print("移除旧章节标识:", removed_count)

    return cleaned_text


cleaned_text = remove_old_chapter_markers(original_text)


# ============================================================
# 6. 将原文拆分成分析单元
# ============================================================

def split_text_units(text):
    """
    优先使用空行作为段落分隔符。

    如果全文没有空行，则按非空行拆分。

    注意：
    这里只是为了让模型分析章节结构。
    后续输出正文仍然使用这些单元的原始文字，
    不让模型重新生成正文。
    """

    text = text.strip()

    if not text:
        raise ValueError("清理旧章节标识后，正文为空。")

    # 优先按照空行拆分
    units = re.split(r"\n[ \t]*\n+", text)

    units = [
        unit.strip("\n")
        for unit in units
        if unit.strip()
    ]

    # 如果全文基本没有空行，则按行拆分
    if len(units) <= 1:

        units = [
            line
            for line in text.split("\n")
            if line.strip()
        ]

    if not units:
        raise ValueError("没有找到有效正文内容。")

    return units


text_units = split_text_units(cleaned_text)

print("分析单元数量:", len(text_units))


# ============================================================
# 7. 加载 Qwen3-4B-Instruct-2507 模型
# ============================================================
model_id = "Qwen/Qwen3-4B-Instruct-2507"

print("\n正在加载 Qwen3-4B-Instruct-2507...")

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

tokenizer = AutoTokenizer.from_pretrained(
    model_id
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=quantization_config,
    device_map="auto",
    dtype=torch.bfloat16
)

model.eval()

print("模型加载完成！")


# ============================================================
# 8. 模型通用调用函数
# ============================================================

def ask_model(
    system_prompt,
    user_prompt,
    max_new_tokens=MAX_NEW_TOKENS,
    temperature=TEMPERATURE
):

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=False
    )

    input_length = inputs["input_ids"].shape[1]

    # 防止单次输入超过预设上下文预算
    if input_length > MAX_INPUT_TOKENS:
        raise ValueError(
            f"模型输入达到 {input_length} tokens，"
            f"超过设置的 {MAX_INPUT_TOKENS} tokens。"
            "请减小章节内容采样长度。"
        )

    inputs = {
        key: value.to(model.device)
        for key, value in inputs.items()
    }

    generation_args = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "repetition_penalty": 1.05
    }

    if temperature > 0:

        generation_args["temperature"] = temperature
        generation_args["top_p"] = 0.8

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            **generation_args
        )

    generated_tokens = outputs[0][input_length:]

    result = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    del inputs
    del outputs

    return result


# ============================================================
# 9. 解析模型返回的 JSON
# ============================================================

def extract_json(text):

    text = text.strip()

    # 去掉可能存在的 Markdown 代码块
    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"\s*```$",
        "",
        text
    )

    try:
        return json.loads(text)

    except json.JSONDecodeError:
        pass

    # 尝试从多余文字中提取 JSON 对象
    match = re.search(
        r"\{[\s\S]*\}",
        text
    )

    if match:

        try:
            return json.loads(match.group(0))

        except json.JSONDecodeError:
            pass

    raise ValueError(
        "模型没有返回有效 JSON：\n" + text
    )


# ============================================================
# 10. 自动识别章节边界
# ============================================================

def prepare_unit_for_analysis(unit, index):

    content = unit.strip()

    if len(content) > MAX_UNIT_CHARS:

        content = content[:MAX_UNIT_CHARS] + "……"

    return f"[{index}] {content}"


def analyze_chapter_boundaries(units):

    system_prompt = """
你是一名专业的中文小说编辑，擅长分析小说结构。

你的任务是阅读一组连续的小说段落，
判断其中哪些段落是新章节的开始。

请根据以下因素综合判断：

1. 故事情节是否出现明显的新阶段。
2. 时间是否发生明显跳跃。
3. 场景是否发生明显转换。
4. 人物关系或故事主线是否进入新的发展阶段。
5. 叙事结构是否适合在此处开启新章节。

严格遵守以下规则：

1. 不要把每个自然段都划分为新章节。
2. 不要因为人物对话、普通场景变化就随意拆章。
3. 一个章节应该包含相对完整的故事发展。
4. 章节长度应尽量自然、均衡。
5. 不要为了追求章节数量而强行拆分。
6. 只判断章节开始的位置，不修改原文。
7. 当前窗口的第一段可能是上一章节的延续，
   不要默认它就是新章节。
8. 如果没有明显的新章节开始，可以返回空数组。
9. 原文可能包含旧章节编号或旧章节分隔标记，
   这些标记不代表新的章节边界，必须忽略。
10. 不得因为原文曾经使用（一）、（二）、（三）等编号，就沿用原来的章节划分。
11. 必须独立分析故事内容，根据情节发展、时间变化、场景转换和叙事完整性重新判断章节边界。
12. 如果原文中连续多个旧章节实际上属于同一个完整故事阶段，可以合并为一个新章节。
13. 如果原文中一个旧章节包含多个明显独立的故事阶段，也可以重新拆分成多个新章节。

只返回 JSON，不要输出解释。

格式：

{
  "chapter_starts": [5, 18, 31]
}

其中数字代表当前窗口中的段落编号。
编号从 1 开始。
"""

    chapter_starts = {0}
    total = len(units)
    step = WINDOW_SIZE - WINDOW_OVERLAP

    if step <= 0:
        raise ValueError(
            "WINDOW_SIZE 必须大于 WINDOW_OVERLAP。"
        )

    window_number = 0

    print("\n开始自动分析章节边界...\n")

    for start in range(0, total, step):
        end = min(
            start + WINDOW_SIZE,
            total
        )

        window_units = units[start:end]

        # 最后一轮没有新的内容时停止
        if not window_units:
            break

        window_number += 1

        print(
            f"[窗口 {window_number}] "
            f"分析段落 {start + 1} - {end}",
            flush=True
        )

        content = "\n\n".join(
            prepare_unit_for_analysis(
                unit,
                index + 1
            )
            for index, unit in enumerate(window_units)
        )

        user_prompt = f"""
请分析以下小说内容，判断哪些段落是新章节的开始。

当前窗口对应原文段落：
{start + 1} - {end}

小说内容：

{content}

请严格按照 JSON 格式返回章节起点。

注意：
- 段落编号是当前窗口内的编号，从 1 开始。
- 当前窗口第一段可能是上一章节的延续。
- 不要将普通段落或普通对话误判为新章节。
- 只返回有明确章节意义的起点。
"""

        try:
            result = ask_model(
                system_prompt,
                user_prompt,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=0
            )

            data = extract_json(result)

            local_starts = data.get(
                "chapter_starts",
                []
            )

            # 当前窗口负责的全局范围。
            # 重叠部分交给后续窗口分析。
            owned_end = min(
                start + step,
                total
            )

            for local_number in local_starts:
                if not isinstance(local_number, int):
                    continue

                if not 1 <= local_number <= len(window_units):
                    continue

                global_index = start + local_number - 1

                # 第一段无论如何都是第一章
                if global_index == 0:
                    continue

                # 只接受当前窗口负责的段落
                if global_index >= owned_end:
                    continue

                chapter_starts.add(global_index)

        except Exception as e:

            print(
                f"窗口分析失败：{e}"
            )

            raise

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if end >= total:
            break

    result = sorted(chapter_starts)

    return result


chapter_start_indexes = analyze_chapter_boundaries(
    text_units
)

print("\n" + "=" * 60)
print("自动章节划分完成")
print("=" * 60)

print("原始分析单元数量:", len(text_units))
print("识别章节数量:", len(chapter_start_indexes))


# ============================================================
# 11. 根据 AI 识别的起点拆分正文
# ============================================================

def split_into_chapters(units, start_indexes):
    chapters = []

    for i, start in enumerate(start_indexes):
        if i + 1 < len(start_indexes):
            end = start_indexes[i + 1]
        else:
            end = len(units)

        body = "\n\n".join(
            units[start:end]
        )

        chapters.append({
            "number": i + 1,
            "start": start + 1,
            "end": end,
            "body": body
        })

    return chapters


chapters = split_into_chapters(
    text_units,
    chapter_start_indexes
)

print("实际生成章节:", len(chapters))


# ============================================================
# 12. 准备章节标题分析内容
# ============================================================

def prepare_chapter_sample(
    text,
    max_chars=MAX_CHAPTER_CHARS
):

    text = text.strip()

    if len(text) <= max_chars:
        return text

    part = max_chars // 3
    beginning = text[:part]

    middle_start = max(
        0,
        len(text) // 2 - part // 2
    )

    middle = text[
        middle_start:middle_start + part
    ]

    ending = text[-part:]

    return (
        beginning
        + "\n\n[中间内容节选]\n\n"
        + middle
        + "\n\n[结尾内容节选]\n\n"
        + ending
    )


# ============================================================
# 13. AI 自动生成章节标题
# ============================================================

def generate_chapter_title(
    chapter_number,
    chapter_text
):

    sample = prepare_chapter_sample(
        chapter_text
    )

    system_prompt = """
你是一名专业的中文小说编辑。

请根据小说章节的实际内容，
创作一个简洁、有文学感、符合剧情的章节标题。

严格遵守：

1. 只生成一个标题。
2. 标题必须符合本章实际内容。
3. 不得凭空编造剧情。
4. 不要直接使用章节中的第一句话。
5. 不要过度剧透。
6. 不要输出章节编号。
7. 不要输出解释、分析或其他文字。
8. 不要改写或续写小说内容。
9. 标题建议为 4 至 12 个汉字。

只输出标题本身。
"""

    user_prompt = f"""
请为第 {chapter_number} 章生成一个合适的中文标题。

本章内容：

{sample}
"""

    result = ask_model(
        system_prompt,
        user_prompt,
        max_new_tokens=TITLE_MAX_NEW_TOKENS,
        temperature=TEMPERATURE
    )

    # 清理标题格式
    result = result.replace("#", "").strip()

    result = result.strip(
        "\"'「」『』《》【】"
    )

    result = result.split("\n")[0].strip()

    if not result:
        result = f"第{chapter_number}章"

    return result


# ============================================================
# 14. 生成所有章节标题
# ============================================================

chapter_titles = []

print("\n" + "=" * 60)
print("开始生成章节标题")
print("=" * 60)

for index, chapter in enumerate(
    chapters,
    start=1
):

    print(
        f"\n[{index}/{len(chapters)}] "
        f"正在分析第 {index} 章...",
        flush=True
    )

    title = generate_chapter_title(
        index,
        chapter["body"]
    )

    chapter_titles.append(title)

    print("章节标题:", title)

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# 15. 整理正文格式
# ============================================================

def format_body(text):
    text = text.strip("\n")

    # 连续三个及以上换行压缩为两个换行
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text


# ============================================================
# 16. 创建 Markdown
# ============================================================

def build_markdown(
    title,
    chapters,
    chapter_titles
):
    output = []

    output.append(f"# {title}")
    output.append("")

    for chapter, chapter_title in zip(
        chapters,
        chapter_titles
    ):
        number = chapter["number"]

        body = format_body(
            chapter["body"]
        )

        output.append(
            f"## 第{number}章：{chapter_title}"
        )

        output.append("")

        if body:
            output.append(body)

        output.append("")

    return "\n".join(output).rstrip() + "\n"


markdown_text = build_markdown(
    novel_title,
    chapters,
    chapter_titles
)


# ============================================================
# 17. 正文完整性检查
# ============================================================

def normalize_for_comparison(text):
    # 忽略空格、换行差异
    return re.sub(
        r"\s+",
        "",
        text
    )


# 原始清理后正文
original_bodies = normalize_for_comparison(
    "\n\n".join(text_units)
)

# 拆分后重新拼接正文
reconstructed_bodies = normalize_for_comparison(
    "\n\n".join(
        chapter["body"]
        for chapter in chapters
    )
)

if original_bodies != reconstructed_bodies:
    raise RuntimeError(
        "正文完整性检查失败！"
        "章节拆分前后的正文不一致。"
    )

print("\n[PASS] 正文完整性检查通过。")


# ============================================================
# 18. 保存 Markdown
# ============================================================

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:
    f.write(markdown_text)


# ============================================================
# 19. 输出章节报告
# ============================================================

report = []

for chapter, title in zip(
    chapters,
    chapter_titles
):
    report.append({
        "chapter": chapter["number"],
        "title": title,
        "start_unit": chapter["start"],
        "end_unit": chapter["end"],
        "characters": len(chapter["body"])
    })


REPORT_FILE = str(
    Path(OUTPUT_FILE).with_name(
        Path(OUTPUT_FILE).stem + "_chapter_report.json"
    )
)

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        report,
        f,
        ensure_ascii=False,
        indent=2
    )


# ============================================================
# 20. 显示最终结果
# ============================================================

print("\n" + "=" * 60)
print("小说整理完成！")
print("=" * 60)

print("小说标题:", novel_title)
print("原始字符数量:", len(original_text))
print("分析单元数量:", len(text_units))
print("自动划分章节数量:", len(chapters))
print("生成章节标题数量:", len(chapter_titles))
print("Markdown 文件:", OUTPUT_FILE)
print("章节报告:", REPORT_FILE)
print("Markdown 字符数量:", len(markdown_text))


print("\n" + "=" * 60)
print("章节目录")
print("=" * 60)

for chapter, title in zip(
    chapters,
    chapter_titles
):
    print(
        f"第{chapter['number']}章：{title}"
        f"（{chapter['start']}-{chapter['end']}）"
    )


if SHOW_CHAPTER_PREVIEW:
    print("\n" + "=" * 60)
    print("章节正文预览")
    print("=" * 60)

    for chapter, title in zip(
        chapters,
        chapter_titles
    ):
        print(
            f"\n第{chapter['number']}章：{title}"
        )

        print("-" * 50)

        print(
            chapter["body"][:300]
        )

        if len(chapter["body"]) > 300:
            print("......")


print("\n全部处理完成！")

"""
开始自动分析章节边界...

[窗口 1] 分析段落 1 - 40
[窗口 2] 分析段落 33 - 72
[窗口 3] 分析段落 65 - 104
[窗口 4] 分析段落 97 - 136
[窗口 5] 分析段落 129 - 168
[窗口 6] 分析段落 161 - 169

============================================================
自动章节划分完成
============================================================
原始分析单元数量: 169
识别章节数量: 10
实际生成章节: 10

============================================================
开始生成章节标题
============================================================

[1/10] 正在分析第 1 章...
章节标题: 荒野孤男遇绝色

[2/10] 正在分析第 2 章...
章节标题: 荒郊遇侠女

[3/10] 正在分析第 3 章...
章节标题: 误入江湖情缘始

[4/10] 正在分析第 4 章...
章节标题: 梦碎高家门

[5/10] 正在分析第 5 章...
章节标题: 仇报之后，情劫初生

[6/10] 正在分析第 6 章...
章节标题: 初尝人事

[7/10] 正在分析第 7 章...
章节标题: 夜烛熄处，心事初明

[8/10] 正在分析第 8 章...
章节标题: 假母之谜

[9/10] 正在分析第 9 章...
章节标题: 守贞反噬

[10/10] 正在分析第 10 章...
章节标题: 英莲离去，王二堕落

[PASS] 正文完整性检查通过。

============================================================
小说整理完成！
============================================================
小说标题: 侠女
原始字符数量: 26150
分析单元数量: 169
自动划分章节数量: 10
生成章节标题数量: 10
Markdown 文件: ./data/output/侠女.md
章节报告: data/output/侠女_chapter_report.json
Markdown 字符数量: 26275

============================================================
章节目录
============================================================
第1章：荒野孤男遇绝色（1-16）
第2章：荒郊遇侠女（17-30）
第3章：误入江湖情缘始（31-49）
第4章：梦碎高家门（50-69）
第5章：仇报之后，情劫初生（70-81）
第6章：初尝人事（82-113）
第7章：夜烛熄处，心事初明（114-127）
第8章：假母之谜（128-145）
第9章：守贞反噬（146-158）
第10章：英莲离去，王二堕落（159-169）

全部处理完成！
"""
