# Math-AI-Support

Trợ lý Toán học cho học sinh lớp 6–9, dựa trên SGK chính thống, sử dụng **RAG + Qwen2.5-1.5B**.

## Tính năng
- Trả lời theo giáo trình Toán THCS (lớp 6–9)
- Giải bài theo 3 bước: phân tích → trình bày → kết luận
- Hỗ trợ công thức LaTeX
- Giao diện chat thân thiện (Gradio)

## Cài đặt

```bash
git clone https://github.com/minhvuogdzz/Math-AI-Support.git
pip install -r requirements.txt

## chạy mô hình
cd src 
python3 app.py

#Lưu ý: Chạy trên GPU Kaggle