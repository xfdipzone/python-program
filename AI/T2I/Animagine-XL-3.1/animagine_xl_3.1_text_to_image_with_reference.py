# coding=utf-8
import os
import torch
import translators as ts
from PIL import Image
from IPython.display import display
from diffusers import StableDiffusionXLImg2ImgPipeline, EulerAncestralDiscreteScheduler

"""
根据参考图与自然语言文本内容生成动漫图片（基于 Animagine XL 3.1）

模型：
https://huggingface.co/cagliostrolab/animagine-xl-3.1
旗舰级的 6.9B 二次元动漫图像生成模型，支持精准标签控制与角色高度还原，在日系插画质感、复杂提示词遵循与多细节角色立绘生成上具备出色表现

dependency packages
!pip install -q diffusers transformers accelerate invisible-watermark OmegaConf translators pillow
"""
# 图片尺寸处理
# 调整为最接近的 8 的倍数
def align_to_8(size):
    return max(8, ((size + 4) // 8) * 8)


# 保存生成的图片目录
output_dir = "data/generated"

# 检查保存的目录，如不存在则创建目录
os.makedirs(output_dir, exist_ok=True)

# 生成的图片路径
output_image = os.path.join(output_dir, "animagine-xl-3.1_with_reference.jpg")

# 参考图片
reference_image_path = "data/reference.jpg"

# 检查参考图片是否存在
if not os.path.exists(reference_image_path):
    raise FileNotFoundError(
        f"参考图片不存在: {reference_image_path}"
    )

reference_image = Image.open(reference_image_path).convert("RGB")

# Prompt
prompt = """
以参考照片为基础，创作精致、高细节的日系动漫风格插画。
忠实还原原图人物的面容特征、表情及神态，眼睛清澈有神，面部细节丰富，肌肤质感细腻，保持自然协调的五官比例。
"""

# 固定好二次元常用的反向提示词
negative_prompt = """
nsfw, lowres, bad anatomy, bad hands,
text, error, missing fingers, extra digits,
worst quality, low quality, blurry,
deformed, distorted face, duplicate,
extra limbs, unnatural proportions
"""

# 参考图缩放处理
# 适配 Stable Diffusion XL 的 VAE 编码与潜空间计算要求
# 减少尺寸不兼容的问题
original_width, original_height = reference_image.size

# 计算符合要求的尺寸
image_width = align_to_8(original_width)
image_height = align_to_8(original_height)

# 调整参考图片尺寸
if reference_image.size != (image_width, image_height):
    reference_image = reference_image.resize(
        (image_width, image_height),
        Image.Resampling.LANCZOS
    )

# 生成的图片尺寸（与参考图一致）
image_width = reference_image.width
image_height = reference_image.height

# 推理步数
num_inference_steps = 28

# 图生图强度（越小越接近参考图）
strength = 0.45

# 模型
model_id = "cagliostrolab/animagine-xl-3.1"


# 加载模型
print("开始加载 Animagine XL 3.1")

pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
    model_id,
    dtype=torch.float16,
    use_safetensors=True
).to("cuda")

pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
    pipe.scheduler.config
)
pipe.enable_attention_slicing()

print("✨ 模型加载成功！")


# 翻译中文提示词
try:
    english_prompt = ts.translate_text(
        prompt, from_language="zh", to_language="en", translator="google")

    # 强制在开头加上二次元最核心的质量标签
    final_prompt = f"masterpiece, best quality, {english_prompt}"

except Exception as e:
    print("翻译失败，降级使用默认英文提示词。")
    raise e


# 开始生成
print("开始进行动漫风格转换")

with torch.inference_mode():
    result = pipe(
        prompt=final_prompt,
        negative_prompt=negative_prompt,
        width=image_width,
        height=image_height,

        # 输入参考图片
        image=reference_image,

        # 图像转换强度
        strength=strength,

        num_inference_steps=num_inference_steps,
        guidance_scale=5.5
    )

    image = result.images[0]

# 保存图片
image.convert("RGB").save(output_image, format="JPEG", quality=95)

# 显示参考图
print("参考图\n")

display(reference_image)

# 显示图片
print("\n生成的图片\n")

display(image)
