# Kế hoạch ghi trước khi đo

Ngày: 08/12/2026 (Asia/Bangkok). Model Qwen3-0.6B, nhỏ nhất trong các tier của repo, để giảm tải laptop. Engine llama.cpp b12977 Windows x64 CPU; giới hạn 4 luồng trên 12 CPU logic. Không chạy đồng thời các phép đo model.

- KV: tính cả 5 config có sẵn; đối chiếu server Qwen3-0.6B, context 4096, KV f16; sai lệch mục tiêu ≤ 2%. KV q8_0 là bổ sung nếu chạy được.
- Prompt: 20 lượt mỗi biến thể A/reuse 0, B/reuse 0, B/reuse 256; dự đoán A nhanh hơn vì prefix ổn định. B/reuse 256 dự kiến vẫn kém A khi timestamp thay đổi; đây là giả thuyết dựa trên README, không phải khám phá độc lập. Đọc cả prompt_n và cache_n.
- Quant: Q4_K_M, Q8_0, BF16; 3 lần lặp pp512/tg128. KLD 8 chunk × 512 token, base BF16 tạo từ data/logix/kld_text.txt. Cùng 30 task Việt, cùng seed 0/temperature 0; BF16 là tham chiếu điểm Việt. Ngưỡng trong gate.json: mean KLD ≤ 0.10, same-top ≥ 90%, tụt điểm Việt ≤ 5 điểm phần trăm. Không nới ngưỡng để model qua gate.
- Sweep: ưu tiên bản nhỏ nhất qua gate; nếu không bản nào qua, chỉ báo kết quả thử nghiệm và không khuyến nghị ship. Open-loop Poisson seed 22, shared prefix, 20 request/mức, 32 token output cố định, warm-up mọi slot. Đo np=1,2,4; context=4096 × np. SLO ghi trước: TTFT p95 ≤ 2 giây, ITL trung bình mỗi request ≤ 100 ms. Báo cả knee theo TTFT của starter và khả năng thỏa cả hai SLO. Dự đoán CPU laptop có thể hợp np=1 hoặc 2 hơn np=4.
- Chọn rate sau warm-up để phủ vùng tải nhẹ tới quá tải, cùng rate cho mọi số slot; ít nhất 4 mức mỗi đường. Không coi hàng chờ tăng hoặc lỗi là knee. Model nhỏ, p95 chỉ từ 20 request và ứng dụng nền là giới hạn cần báo cáo.

Chỉ sử dụng số đo máy hiện tại. Số trong reference/ chỉ là minh họa, không sao chép thành kết quả.
