# Base 基础应用

基础 AI 应用，展示 AI 一些基本功能

## 功能示例列表

- [AI 写情信](./write_love_letter.py)

  让 AI 写一封情信

- [AI 查询产品价格范围](./product_price_range.py)

  让 AI 预测一件产品的销售价格范围

- [AI 情感分析评论](./sentiment_analysis.py)

  让 AI 根据正面与负面的评论例子，判断给出的评论是正面还是负面

- [AI 客服](./customer_service.py)

  让 AI 根据提示，返回客服回复用户的内容（随机多种回复文案）

- [AI 聊天机器人 V1](./chat_robot_v1.py)

  让 AI 根据用户提问与对话上下文回答问题

  版本 1，所有提问与回答都会作为下次提问的上下文数据

- [AI 游戏百科全书](./game_encyclopedia.py)

  让 AI 身份是游戏百科全书，与用户进行对话，回答用户提出的游戏问题

- [OpenAI GPT 模型编码](./gpt_models_encoding.py)

  获取 OpenAI GPT 模型使用的编码

- [AI 检测文字内容是否符合法规](./moderation.py)

  检测文字内容是否符合法规

  包含 `hate`, `hate/threatening`, `self-harm`, `sexual`, `sexual/minors`, `violence`, `violence/graphic` 则不符合法规

- [AI 文本插入器](./text_inserter.py)

  让 AI 根据前文与后文，插入中间文本内容

- [AI 产品数据生成器](./product_data_generator.py)

  让 AI 根据需求，生成产品数据用于测试

- [AI 解析魔方信息](./rubiks_cube_recognizer.py)

  将魔方图片提交给 AI，AI 识别魔方并解析，返回 JSON 结构的信息

  <div style="margin-bottom: 14px;">
  <details>
  <summary>点击展开查看</summary>
  <p>魔方图片</p>
  <img src="./data/cube.jpg" />
  <p>解析结果</p>

  ```json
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
  ```

  </details>
  </div>
