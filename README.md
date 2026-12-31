# ClipAuto Vietnamese TTS Server (Free)

Backend nhỏ tạo giọng đọc tiếng Việt miễn phí (`vi-VN-HoaiMyNeural` / `vi-VN-NamMinhNeural`) bằng `edge-tts` để ghép thẳng vào video trên **clipautovn.netlify.app**.

## Triển khai miễn phí lên Render.com
1. Tạo 1 repository mới trên GitHub (ví dụ `clipauto-tts`), upload 3 file `app.py`, `requirements.txt`, `render.yaml` vào đó.
2. Vào Render.com → đăng nhập bằng GitHub → chọn **New +** → **Blueprint** (hoặc **Web Service**) → chọn repo `clipauto-tts`.
3. Chờ vài phút deploy xong, copy đường link có dạng `https://clipauto-tts-vn.onrender.com`.
4. Dán link đó vào mục **Giọng đọc Việt miễn phí** trong tab **Âm thanh** trên web ClipAuto!
