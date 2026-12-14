# coding=utf-8
import os
from openai import OpenAI
from google.colab import userdata
from IPython.display import display
from PIL import Image

"""
AI 解析魔方信息

dependency packages
!pip install openai pillow ipython
"""
client = OpenAI(
    api_key=userdata.get("API_KEY"),
    base_url=userdata.get("AI_BASE_URL")
)

COMPLETION_MODEL = userdata.get("AI_DEFAULT_MODEL")

# 系统提示词
SYSTEM_PROMPT = """
你是一套专业的魔方贴纸颜色识别系统。

**任务：**
分析提供的图片。图片中包含一个标准 3×3 魔方的单个面。

识别该面上全部 9 个贴纸的实际可见颜色。

**读取顺序：**
从左上角开始，按照从左到右、从上到下的顺序逐行读取。

**颜色标签：**
- W = 白色（White）
- Y = 黄色（Yellow）
- R = 红色（Red）
- O = 橙色（Orange）
- B = 蓝色（Blue）
- G = 绿色（Green）
- UNKNOWN = 无法有把握地识别颜色

**重要：红色与橙色的区分**

**红色（RED）：**
- 深红色
- 暗红色
- 猩红色

**橙色（ORANGE）：**
- 鲜橙色
- 浅橙色
- 珊瑚橙色
- 橙红色

红色和橙色是两种不同的颜色。

不要仅仅因为贴纸中含有红色成分，就将其归类为红色。

不要仅仅因为贴纸颜色较亮，就将其归类为橙色。

请根据贴纸的实际色相进行比较和判断。

**图像分析规则：**

1. 独立识别全部 9 个贴纸的颜色。
2. 根据贴纸在图片中的实际位置读取颜色。
3. 忽略贴纸周围的黑色塑料边框。
4. 忽略周围的背景。
5. 不要利用中心贴纸的颜色来推断其他贴纸的颜色。
6. 不要假设魔方存在任何固定的颜色排列。
7. 不要凭空猜测或编造颜色。
8. 如果某个贴纸的颜色确实无法明确判断，请使用 UNKNOWN。
9. 最终结果必须严格为 3 行、3 列。
10. 不要单独返回中心贴纸字段。
11. 不要返回置信度评分。

**返回格式：**

仅返回合法的 JSON，格式如下：

```json
{
	"cube": "3x3",
    "center": "COLOR",
    "grid": [
        ["COLOR", "COLOR", "COLOR"],
        ["COLOR", "COLOR", "COLOR"],
        ["COLOR", "COLOR", "COLOR"]
    ],
    "unknown_count": 0,
    "confidence": 0.95,
    "valid": true
}
```

cube: 魔方的阶x阶
center: 魔方中心块颜色
grid: 一个二维数组，返回整个魔方每一个方块的颜色
unknown_count: 未知方块的颜色
confidence: 你判断返回的魔方块颜色准确率，范围 0-100
valid: boolean true/false 表示是否能解析出魔方颜色

以上示例仅用于展示 JSON 格式。

**绝对不要照抄示例中的颜色排列。**

请根据实际图片独立识别并返回结果。
"""

# 魔方图片路径
image_path = "data/cube.jpg"


# 上传本地图片到 DeepSeek Files API，返回 file_id
# :param image_path (str): 本地图片文件路径（相对或绝对路径）
# :param expires_seconds (int): 文件过期时间（秒），从创建时刻起算，默认 3600
# :return: 上传成功后返回的 file_id（如 "file-api-xxxxxxxx"）
def upload_image(image_path: str, expires_seconds: int = 3600) -> str:
    # 检查图片是否存在
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"图片不存在或不是文件: {image_path}")

    # 上传
    try:
        with open(image_path, "rb") as f:
            uploaded = client.files.create(
                file=f,
                purpose="user_data",
                extra_body={
                    "expires_after": {
                        "anchor": "created_at",
                        "seconds": expires_seconds
                    }
                }
            )

        return uploaded.id

    except Exception as e:
        raise RuntimeError(f"上传图片失败: {image_path}") from e


# 根据 file_id 删除已上传到 DeepSeek Files API 的文件
# :param file_id (str): 上传接口返回的 file_id (如 "file-api-xxxxxxxx")
# :return: 删除成功返回 True
def delete_image(file_id: str) -> bool:
    try:
        response = client.files.delete(file_id)
        return response.deleted
    except Exception as e:
        raise RuntimeError(f"删除文件失败: {file_id}") from e


# 调用 AI 解析魔方
# :param file_id (str): 上传到 DeepSeek Files API 的 file_id
# :return: AI 解析的信息 (JSON)
def get_response(file_id: str) -> str:
    try:
        completions = client.chat.completions.create(
            model=COMPLETION_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": SYSTEM_PROMPT},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "file", "file_id": file_id}
                    ],
                }
            ],
            max_tokens=2048,
            n=1,
            stop=None,
            temperature=0.0,
            extra_body={"thinking": {"type": "disabled"}}
        )
    except Exception as e:
        raise e

    message = completions.choices[0].message
    return message.content


# 加载图片并显示
print("魔方图片\n")

image = Image.open(image_path).convert("RGB")
display(image)

# 上传临时图片
try:
    file_id = upload_image(image_path)
    print(f"\nupload success file_id: {file_id}\n")
except FileNotFoundError as e:
    raise e
except RuntimeError as e:
    raise e

# 调用 AI 解析魔方
print(get_response(file_id))

# 删除临时图片
try:
    is_deleted = delete_image(file_id)
    if is_deleted == True:
        print(f"\nfile_id: {file_id} deleted.\n")
    else:
        print(f"\file_id: {file_id} delete fail.\n")
except RuntimeError as e:
    raise e

"""
{
    "cube": "3x3",
    "center": "G",
    "grid": [
        ["B", "W", "O"],
        ["W", "G", "R"],
        ["Y", "B", "W"]
    ],
    "unknown_count": 0,
    "confidence": 0.95,
    "valid": true
}
"""
