# LAB 22 · Serving model bằng số đo trên laptop Windows

Nhóm: DragonFlame · Phạm vi: đo thực tế trên laptop hiện tại, có hỗ trợ AI chuẩn bị script và tổng hợp báo cáo.

Máy: AMD Ryzen 5 6600HS Creator Edition · RAM Windows sử dụng được 13.69 GiB · Windows 11 AMD64 · Python 3.13.2. Chạy CPU, không dùng GPU; LLAMA_THREADS=4 trên 12 CPU logic. Model Qwen3-0.6B là model nhỏ nhất trong tier được repo hỗ trợ.

Engine: llama.cpp version: 1.1.1-dev (build 12977, commit 1579b0254) built with Clang 22.1.8 for Windows x86_64. Ngày đo: 2026-12-08T21:49:24+0700 (Asia/Bangkok, UTC+07).

## Khuyến nghị

**Chưa đủ điều kiện ship dưới cả hai SLO đã đặt.** Qwen3-0.6B-Q8_0 QUA gate chất lượng. Chưa có số slot nào đạt knee TTFT trong dải tải đã thử. Giữ -np 1 làm cấu hình thử tiết kiệm KV cache, không coi đó là knee đã đạt SLO. Chưa xác nhận được mức tải thỏa đồng thời TTFT p95 ≤ 2 s và ITL p95 ≤ 100 ms với hàng chờ ổn định. Giữ nguyên ngưỡng, không biến kết quả thử nghiệm thành cam kết vận hành.

|  | Giá trị | Lấy từ |
| --- | --- | --- |
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 | results/quant.json |
| Số slot (-np) thử nghiệm | 1 | results/sweep.json |
| Knee TTFT (req/s) | — | results/sweep.json |
| Knee đồng thời TTFT và ITL (req/s) | — | results/sweep.json |
| SLO ghi trước khi đo | TTFT p95 ≤ 2 s; ITL ≤ 100 ms | submission/PLAN.md |
| Gate chất lượng | QUA | results/quant.json |

Kế hoạch, dự đoán và SLO được lưu trước khi đo trong [PLAN.md](PLAN.md); gate nằm trong [gate.json](gate.json). Không sử dụng số mẫu trong reference/ làm số đo của máy này.

## 1 · KV calculator

Với attention chuẩn: bytes/token = 2 (K và V) × layers × KV heads × head_dim × bytes/phần tử. Với f16, bytes/phần tử = 2. Qwen3-0.6B: 2 × 28 × 8 × 128 × 2 = 114688 B/token = 112 KiB/token. Ở context 4096: 448 MiB. Số này là KV cache, chưa gồm trọng số model và buffer tính toán.

| Config | Layers | KV heads | Head dim | B/token f16 | MiB @4096 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B.json | 28 | 8 | 128 | 114688 | 448.00 |
| Qwen3-1.7B.json | 28 | 8 | 128 | 114688 | 448.00 |
| Qwen3-14B.json | 40 | 8 | 128 | 163840 | 640.00 |
| Qwen3-4B.json | 36 | 8 | 128 | 147456 | 576.00 |
| Qwen3-8B.json | 36 | 8 | 128 | 147456 | 576.00 |

| KV type | Context | Tính (MiB) | Server (MiB) | Lệch (%) |
| --- | --- | --- | --- | --- |
| f16 | 4096 | 448.00 | 448.00 | 0.00 |
| q8_0 | 4096 | 238.00 | 238.00 | 0.00 |

Server chạy với -v; bộ đọc log bỏ qua lượt fit 0 MiB và lấy cấp phát thực. Hai lần đối chiếu đều khớp trong ngưỡng 2%. KV q8_0 dùng 34/32 byte/phần tử, khác với nén trọng số Q8_0. Không áp công thức này cho hybrid/MLA; hàm hiện có từ chối các cấu hình đó.

![Bộ nhớ KV](../results/kv.svg)

## 2 · Thứ tự prompt

Dự đoán ghi trước: A nhanh hơn vì system và tool cố định ở đầu; B/reuse 256 vẫn kém A khi timestamp đổi. Giả thuyết này dựa trên README đã đọc, không phải phát hiện độc lập. Đã đo 20 lượt/biến thể, sau một lượt warm-up riêng; cùng model Q4_K_M, -np 1, context 8192, n_predict 8, temperature 0. Token đầu được đo ở client, có cả thời gian chờ/prefill.

| Biến thể | Lượt | TTFT median (s) | TTFT median (ms) | prompt_n median | cache_n median |
| --- | --- | --- | --- | --- | --- |
| A·reuse 0 | 20 | 1.424 | 1424 | 42.5 | 2990.0 |
| B·reuse 0 | 20 | 14.445 | 14445 | 3018.5 | 14.0 |
| B·reuse 256 | 20 | 14.527 | 14527 | 3018.5 | 14.0 |

B/reuse 0 có TTFT median bằng 10.14× A; B/reuse 256 bằng 10.20× A. cache_n median tương ứng A/B/B256: 2990.0/14.0/14.0 token. Các số này kiểm chứng giả thuyết trên đúng máy và phiên bản engine đã nêu.

cache_n cho biết token dùng lại, prompt_n là token phải tính mới. Khi timestamp nằm trước khối cố định, token khác ở đầu chặn khớp prefix phía sau. cache-reuse trong phiên bản này phục vụ KV shifting khi bỏ đoạn cũ; không tự bỏ qua token mới của prompt. Không chạy trim-demo tùy chọn.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng đã chốt: mean KLD ≤ 0.1; same-top ≥ 90%; tụt điểm Việt ≤ 5 điểm phần trăm so với BF16. Lý do: Giới hạn sai khác phân phối ở mean KLD 0.10, giữ ít nhất 90% token top-1 và không mất quá 5 điểm phần trăm trên 30 task tiếng Việt so với BF16; không đổi ngưỡng sau khi đo. gate.json sửa lần cuối 2026-12-08T21:13:56; quant.json tạo 2026-12-08T21:31:16+0700.

Cửa 1 dùng base logits BF16 tự tạo từ data/logix/kld_text.txt, 8 chunk × 512 token cho mọi model. Cửa 3 dùng đúng 30 task LogiX tiếng Việt, temperature 0, seed 0, tối đa 32 token; chấm bằng bộ trích đáp án có sẵn. BF16 được đo cùng quy trình và chỉ định làm tham chiếu. pp512 là prefill, tg128 là decode, lặp 3 lần; bảng ghi mean ± stddev do llama-bench trả về.

| Model | GiB | tg128 tok/s ± std | pp512 tok/s ± std | Mean KLD | Same-top % | PPL Q/base | Việt /30 | Tụt điểm % | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B-Q4_K_M | 0.369 | 71.5 ± 2.163 | 356.8 ± 33.314 | 0.059193 | 85.39 | 1.045577 | 17 | 16.67 | TRƯỢT |
| Qwen3-0.6B-Q8_0 | 0.596 | 49.6 ± 1.099 | 227.9 ± 4.296 | 0.001329 | 97.60 | 1.000778 | 22 | 0.00 | QUA |
| Qwen3-0.6B-BF16 | 1.116 | 28.6 ± 0.015 | 228.0 ± 2.409 | -0.000000 | 100.00 | 1.000001 | 22 | 0.00 | QUA |

- Qwen3-0.6B-Q4_K_M.gguf: cửa 1 không đạt ngưỡng KLD hoặc same-top; cửa 3 tụt điểm Việt quá ngưỡng.

- Qwen3-0.6B-Q8_0.gguf: qua cả cửa 1 và cửa 3.

- Qwen3-0.6B-BF16.gguf: qua cả cửa 1 và cửa 3.

So BF16, Qwen3-0.6B-Q4_K_M: decode 2.50×, prefill 1.56×. Đây là tỷ lệ quan sát trong lượt đo này; không giả định quant luôn tăng tốc cả hai pha.

So BF16, Qwen3-0.6B-Q8_0: decode 1.73×, prefill 1.00×. Đây là tỷ lệ quan sát trong lượt đo này; không giả định quant luôn tăng tốc cả hai pha.

Ở lượt đo CPU này, Q4 có prefill 1.56× BF16, còn Q8 là 1.00×. Vì vậy không thể khẳng định mọi quant đều không tăng tốc prefill trên máy này. Đây là khác biệt cần báo cáo so với nhận định định hướng trong README; chưa có đủ thí nghiệm để kết luận nguyên nhân hoặc tách ảnh hưởng nhiệt/ứng dụng nền.

Cửa 2 (needle/context dài) chưa đo, đúng phạm vi tùy chọn của lab; chưa đủ để cam kết chất lượng context 16k/32k. Gate so sánh suy giảm do quant, không chứng minh điểm Việt tuyệt đối của model 0.6B đủ dùng thật.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Model sweep: Qwen3-0.6B-Q8_0.gguf; chọn bản có file nhỏ nhất qua gate. Open-loop Poisson (rescale cuối chuỗi về n/rate theo starter), seed 22, 20 request/mức; shared prefix, ignore_eos, output 32 token, cùng rate cho mọi np. Warm-up hai vòng trên mọi slot và một request riêng. Context 4096 × np, nên mỗi slot có 4096 token. Không chạy đồng thời các phép đo model.

| np | Context tổng | Mức tải đã đo | Knee TTFT req/s | Knee cả TTFT/ITL req/s | Goodput cao nhất req/s |
| --- | --- | --- | --- | --- | --- |
| 1 | 4096 | 4 | — | — | 0.082 |
| 2 | 8192 | 4 | — | — | 0.049 |
| 4 | 16384 | 4 | — | — | 0.058 |

Tốc độ hoàn thành cao nhất quan sát được (kể cả các mức trượt SLO): np=1: 0.268 req/s; np=2: 0.276 req/s; np=4: 0.443 req/s. Không dùng các giá trị này thay cho goodput hoặc knee: hoàn thành được request không đồng nghĩa đáp ứng độ trễ đã hứa.

Ở cùng mức tải thấp nhất, ITL p50: np=1: 68.9 ms; np=2: 148.7 ms; np=4: 117.3 ms. KV f16 tính theo cấu hình 0.6B là 448 MiB mỗi slot (chưa gồm trọng số/buffer), nên np=1/2/4 cần 448/896/1792 MiB KV. Thêm slot có chi phí RAM và nhịp decode; lựa chọn phải tôn trọng cả hai SLO.

Ở mức 0.169 req/s, TTFT p95 tốt nhất trong ba cấu hình thuộc np=4: 2.276 s; ITL p95 của cấu hình này là 264.9 ms. Đánh giá thêm slot vì vậy cần nhìn đồng thời cột TTFT và ITL, không chỉ so thời gian token đầu.

knee_rate giữ định nghĩa starter: mức cao nhất liên tiếp còn TTFT p95 ≤ 2 s, không lỗi và hàng chờ ổn định. joint_knee_rate thêm điều kiện p95 của ITL trung bình mỗi request ≤ 100 ms; đây là kiểm tra bảo thủ cho cả hai SLO. Goodput chỉ tính request có TTFT và ITL trung bình đều đạt ngưỡng. Không lấy điểm may mắn sau lần trượt đầu làm knee.

| np | Rate req/s | TTFT p95 s | ITL p50 ms | ITL p95 ms | Achieved req/s | Goodput req/s | Ổn định | Lỗi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.169 | 7.052 | 68.9 | 73.9 | 0.164 | 0.082 | có | 0 |
| 1 | 0.337 | 13.162 | 66.4 | 79.4 | 0.265 | 0.027 | có | 0 |
| 1 | 0.675 | 26.589 | 65.6 | 74.0 | 0.268 | 0.017 | không | 4 |
| 1 | 1.349 | 27.731 | 63.9 | 70.4 | 0.268 | 0.022 | không | 8 |
| 2 | 0.169 | 8.144 | 148.7 | 203.4 | 0.164 | 0.049 | có | 0 |
| 2 | 0.337 | 10.827 | 155.7 | 169.2 | 0.276 | 0.000 | có | 0 |
| 2 | 0.675 | 23.544 | 161.6 | 185.3 | 0.268 | 0.000 | không | 4 |
| 2 | 1.349 | 21.816 | 119.2 | 187.1 | 0.134 | 0.000 | không | 14 |
| 4 | 0.169 | 2.276 | 117.3 | 264.9 | 0.165 | 0.058 | có | 0 |
| 4 | 0.337 | 3.234 | 213.5 | 272.1 | 0.308 | 0.000 | có | 0 |
| 4 | 0.675 | 10.175 | 235.6 | 263.9 | 0.443 | 0.000 | có | 0 |
| 4 | 1.349 | 24.709 | 241.4 | 274.2 | 0.404 | 0.000 | không | 2 |

Dự đoán trước đo: np=1 hoặc 2 có thể hợp CPU laptop hơn np=4. Thực tế, np=4 có tốc độ hoàn thành cao nhất quan sát được, còn np=1 có goodput cao nhất trên lưới đã đo. Chưa kiểm chứng được dự đoán về knee vì không đường nào đạt SLO từ mức đầu. Giữ np=1 cho thử nghiệm ít RAM; không coi số slot này là cấu hình đã đủ SLO. Không nới SLO sau khi xem kết quả. Mức cao nhất còn đạt là giá trị trên lưới rate đã đo, chưa phải ngưỡng chính xác liên tục.

Nếu ngay mức tải thấp nhất của một đường đã trượt, knee của đường đó là null (chưa tìm thấy trong dải đã thử), không phải 0 req/s và không chứng minh mọi mức tải thấp hơn đều thất bại. Các cụm request gần nhau trong chuỗi Poisson có thể gây chờ dù tải trung bình thấp; cần khảo sát rate thấp hơn nếu muốn tìm ngưỡng triển khai thật.

![Open-loop sweep](../results/sweep.svg)

## Giới hạn

- Qwen3-0.6B thay model 8B của đề theo yêu cầu giảm tải. Không suy rộng điểm chất lượng hoặc tốc độ sang 8B.
- 4 luồng CPU là cấu hình tiết kiệm tải đã chọn; không tìm tối ưu mọi số luồng hay dùng GPU. RAM trống và ứng dụng nền có thể thay đổi.
- 3 lần lặp benchmark, 20 request/mức: p95 là giá trị thứ 19, có nhiễu; không có khoảng tin cậy hay soak test dài.
- Cửa 1 chỉ 8 chunk × 512 token trên văn bản synthetic LogiX; 30 task Việt quá ít để đại diện mọi tình huống.
- Tải dùng shared prefix đã warm-up. Tải prefix riêng hoặc khởi động lạnh có thể kém hơn.
- Streaming đo theo sự kiện chứa nội dung; ghép token/chunk của HTTP và lịch chạy Windows có thể ảnh hưởng TTFT/ITL.
- Chưa chạy needle/context dài, np=8, tải burst hay định giá; các phần này không bắt buộc. Chưa triển khai dịch vụ công khai.

## Tái lập và kiểm tra

Trong PowerShell tại thư mục repo: `./tools/run_lab.ps1`. Script thiết lập phiên làm việc, tải model nếu thiếu, chạy tuần tự bốn phần, sinh báo cáo và gọi `python verify.py`. Ngưỡng và kế hoạch phải có trước khi chạy; script không tự sửa gate. Chạy `python -m pytest -q tests` để kiểm tra offline (không gọi API trả phí). Lệnh engine và cấu hình máy nằm trong JSON; log thô ở results/logs/ (giữ cục bộ, được gitignore). Model, base logits và binary cũng giữ cục bộ, không đưa vào Git.

Các sửa hỗ trợ Windows: nhận .exe trong LLAMA_BIN_DIR, dọn tiến trình bằng terminate/wait, ghi thông tin máy, giới hạn và ghi lại 4 luồng cho server/bench/perplexity; sweep đo ít nhất 4 mức trước khi dừng sớm và báo thêm knee cả TTFT/ITL. Test blank report dùng fixture riêng để không phụ thuộc báo cáo đã hoàn thành.
