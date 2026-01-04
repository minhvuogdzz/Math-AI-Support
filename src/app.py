import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch
from .rag import load_rag_chain

# Load model (4-bit)
quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct",
    quantization_config=quant_config,
    device_map="auto",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", trust_remote_code=True)

# Build chain
rag_chain = load_rag_chain(model, tokenizer)

def respond(message, history):
    return rag_chain.invoke(message)

demo = gr.ChatInterface(
    respond,
    title="🎓 Math AI Support - UET",
    examples=[
        "Cách giải phương trình bậc nhất",
        "Định lý Pytago",
        "Công thức tính diện tích tam giác"
    ],
    description="Trợ lý Toán THCS dựa trên SGK. Hỏi thầy bất kỳ kiến thức nào từ lớp 6–9!"
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)