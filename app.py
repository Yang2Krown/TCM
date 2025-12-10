import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr
from ultralytics import YOLO
import cv2
from herb_info import get_herb_info
from openai import OpenAI

# 1. 配置区域 
API_KEY = "xxx"
BASE_URL = "https://api.deepseek.com" 
#MODEL_PATH = '/root/autodl-tmp/TCM_Project/runs/detect/train_v2_yolo11m/weights/best.pt'
MODEL_PATH = 'best.pt'
AVATAR_PATH = "avatar.png" 

# 尝试加载模型
try:
    model = YOLO(MODEL_PATH)
    print("✅ 模型加载成功")
except Exception as e:
    print(f"❌ 模型加载失败: {e}")

# 初始化 AI
client = None
try:
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
except:
    pass

# 2. 核心逻辑 

def process_image_and_chat(image, history):
    if image is None: 
        return None, "请先上传图片", history
    
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    try:
        results = model.predict(image_bgr, conf=0.05)
        res = results[0]
        out_img = cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB)
        
        if len(res.boxes) > 0:
            cls_id = int(res.boxes[0].cls[0])
            name = res.names[cls_id]
            info = get_herb_info(name)
            
            info_display_text = f"""
# 🌿 **{info['name']}**

### ✨ 核心功效
{info['effect']}

### 💊 主治病证
{info['usage']}

### ⚠️ 禁忌提示
{info['warn']}

---
> *系统提示：已同步给右侧 AI 专家。*
"""
            
            ai_msg = "（AI未连接）"
            if client:
                try:
                    prompt = f"我识别到了中药【{info['name']}】。请引用《神农本草经》或《本草纲目》等典籍原文，用古朴专业的语气简要介绍它的核心价值。100字左右。"
                    completion = client.chat.completions.create(
                        model="deepseek-chat",
                        messages=[{"role":"user","content":prompt}],
                        temperature=0.7
                    )
                    ai_msg = completion.choices[0].message.content
                except:
                    pass
            
            if history is None: history = []
            history.append([f"我拍到了一张【{info['name']}】的照片，请帮我分析。", ai_msg])
            
            return out_img, info_display_text, history
            
    except Exception as e:
        return image, f"错误: {str(e)}", history
        
    return image, "### 未能识别\n请调整角度或背景重试。", history


def chat_function(msg, history):
    """处理后续聊天：正常说话"""
    if not msg: return "", history
    if history is None: history = []
    
    ai_reply = "（网络波动或余额不足）"
    if client:
        try:
            msgs = [{"role":"system","content":"你是一位精通药理的中医专家。请用通俗易懂的现代汉语回答用户关于药材吃法、禁忌等问题。态度亲切。"}]
            
            for u, a in history:
                msgs.append({"role":"user","content":u})
                msgs.append({"role":"assistant","content":a})
            msgs.append({"role":"user","content":msg})
            
            resp = client.chat.completions.create(
                model="deepseek-chat", messages=msgs, stream=False
            )
            ai_reply = resp.choices[0].message.content
        except:
            pass
            
    history.append([msg, ai_reply])
    return "", history

# 3. 界面搭建 

theme = gr.themes.Soft(
    primary_hue="emerald",
    secondary_hue="stone",
).set(
    button_primary_background_fill="#10b981",
    button_primary_text_color="white"
)

# 头像检测
avatar_cfg = (None, None)
if os.path.exists(AVATAR_PATH):
    avatar_cfg = (None, AVATAR_PATH)

with gr.Blocks(theme=theme, title="岐黄识草 AI", css="footer {visibility: hidden}") as demo:
    
    with gr.Row():
        gr.Markdown(
            """
            # 🌿 **岐黄识草** · AI 中草药辨识与问诊系统
            > *“神农尝百草，日遇七十二毒，得茶而解之。”*
            """
        )

    with gr.Row():
        # --- 左侧 ---
        with gr.Column(scale=4):
            input_img = gr.Image(label="📸 请上传图片", type="numpy", height=350)
            identify_btn = gr.Button("🔍 望闻问切 ", variant="primary")
            gr.Markdown("### 📜 药材档案")
            output_info = gr.Markdown(value="请上传图片并点击识别...", elem_id="info_card")
            
        # --- 右侧 ---
        with gr.Column(scale=6):
            gr.Markdown("### 🧑‍⚕️ 老中医问诊")
            
            chatbot = gr.Chatbot(
                label="AI 诊疗记录",
                height=650,
                avatar_images=avatar_cfg
            )
            
            with gr.Row(equal_height=True):
                msg_box = gr.Textbox(
                    show_label=False, 
                    container=False, 
                    placeholder="您可以接着问：'这个怎么吃？' 或 '有什么禁忌？'",
                    scale=8
                )
                send_btn = gr.Button("发送", variant="primary", scale=1)

    
    identify_btn.click(process_image_and_chat, [input_img, chatbot], [input_img, output_info, chatbot])
    msg_box.submit(chat_function, [msg_box, chatbot], [msg_box, chatbot])
    send_btn.click(chat_function, [msg_box, chatbot], [msg_box, chatbot])

if __name__ == "__main__":
    
    demo.launch(inbrowser=True)