# Kiểm tra bộ nộp Lab 22

Ngày kiểm tra: 08/12/2026, Asia/Bangkok. Số đo trên AMD Ryzen 5 6600HS Creator Edition, Windows 11, Python 3.13.2, llama.cpp b12977 CPU, 4 luồng.

| Kiểm tra | Kết quả thực tế |
| --- | --- |
| `python -m pytest -q tests` | 45 passed (6.41 s); offline, không dùng API trả phí |
| `python verify.py` | 26 PASS, 0 FAIL, 0 INFO |
| `git diff --check` | Không có lỗi |
| KV | 5 config; 2 lần đối chiếu server, sai lệch 0% |
| Prompt | 60/60 lượt thành công; tính lại median từ từng lượt khớp JSON |
| Quant | 3 bản × 3 lần benchmark; mỗi bản 8 chunk KLD × 512 token |
| Task tiếng Việt | 90 lần chấm, 30/model; không có lỗi truyền tải; điểm và gate đã tính lại từ từng task |
| Sweep | 240 request đo, 3 số slot × 4 mức tải × 20 request, chưa tính warm-up |
| Warm-up | Đủ 2 vòng cho mỗi slot; warm-up và request chạy riêng đều thành công |
| Knee | Tính lại từ từng điểm khớp JSON; cả TTFT knee và joint knee đều null trên dải tải đã thử |
| Đồ thị và tiếng Việt | 4 SVG parse XML được; REPORT UTF-8 không có ký tự thay thế hay ô chưa điền |
| Tiến trình sau phép đo | Không còn llama-server, llama-bench hoặc llama-perplexity chạy |

Q8_0 qua gate chất lượng; Q4_K_M trượt cả cửa phân phối và cửa task Việt. Bộ nộp đầy đủ không đồng nghĩa máy đạt SLO: chưa tìm thấy mức tải đạt TTFT p95 ≤ 2 s trong dải 0.169–1.349 req/s. Báo cáo giữ kết quả này và không nới ngưỡng sau khi đo.

Model `.gguf`, base logits `.kld`, binary `.local/` và log thô `results/logs/` được giữ cục bộ, loại khỏi commit bằng `.gitignore`. Tái lập toàn bộ: `./tools/run_lab.ps1`; việc chạy lại sẽ thay số đo theo tình trạng máy tại thời điểm đó.
