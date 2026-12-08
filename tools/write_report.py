"""Build the submission from this machine's JSON measurements; never read reference results."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from servekit import svgplot


def read(name):
    return json.loads((ROOT / 'results' / name).read_text(encoding='utf-8'))


def num(value, digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def ms(value):
    return num(None if value is None else value * 1000, 1)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in rows])


def main():
    kv, po, qu, sw = [read(n + '.json') for n in ('kv', 'prompt_order', 'quant', 'sweep')]
    selected = next(r for r in qu['rows'] if r['model'] == Path(sw['model']).name)
    joint = [c for c in sw['curves'] if c.get('joint_knee_rate') is not None]
    ttft = [c for c in sw['curves'] if c.get('knee_rate') is not None]
    best = max(joint, key=lambda c: (c['joint_knee_rate'], -c['np'])) if joint else (
        max(ttft, key=lambda c: (c['knee_rate'], -c['np'])) if ttft else min(sw['curves'], key=lambda c: c['np']))
    rate = best.get('joint_knee_rate') if joint else best.get('knee_rate')
    point = next((p for p in best['points'] if p['rate'] == rate), None)
    gate = qu['gate_thresholds']
    passes = selected['gate']['pass']
    measured = selected['model'].removesuffix('.gguf')
    machine = sw['machine']
    lightest = min(sw['curves'], key=lambda c: c['points'][0]['ttft_p95_s'] or float('inf'))
    throughput_best = max(sw['curves'], key=lambda c: max(p['achieved_rps'] for p in c['points']))
    goodput_best = max(sw['curves'], key=lambda c: max(p['goodput_rps'] for p in c['points']))
    prediction_result = ('Chưa kiểm chứng được dự đoán về knee vì không đường nào đạt SLO từ mức đầu. '
                         'Giữ np=1 cho thử nghiệm ít RAM; không coi số slot này là cấu hình đã đủ SLO. '
                         if not ttft else
                         'Đối chiếu dự đoán với knee trong bảng; chỉ dùng knee đồng thời TTFT/ITL để cam kết cả hai SLO. ')
    a = next(r for r in po['runs'] if r['layout'] == 'A')
    b = next(r for r in po['runs'] if r['layout'] == 'B' and r['cache_reuse'] == 0)
    reuse = next(r for r in po['runs'] if r['layout'] == 'B' and r['cache_reuse'] == 256)
    verdict = 'QUA' if passes else 'TRƯỢT'
    if joint and passes:
        recommendation = (f"Khuyến nghị trong phạm vi lab: llama-server **{measured}**, **-np {best['np']}**, "
                          f"prompt cố định ở đầu. Bản này QUA gate; knee đồng thời TTFT/ITL là **{rate:.3f} req/s**, "
                          f"goodput tại mức đó **{point['goodput_rps']:.3f} req/s**. Đây là cấu hình đo trên CPU 4 luồng, không suy rộng sang 8B.")
    else:
        load_verdict = (f"Cấu hình thử nghiệm có knee TTFT cao nhất là -np {best['np']}, knee TTFT {num(rate)} req/s. "
                        if ttft else
                        "Chưa có số slot nào đạt knee TTFT trong dải tải đã thử. Giữ -np 1 làm cấu hình thử tiết kiệm KV cache, không coi đó là knee đã đạt SLO. ")
        recommendation = (f"**Chưa đủ điều kiện ship dưới cả hai SLO đã đặt.** {measured} {verdict} gate chất lượng. "
                          + load_verdict + "Chưa xác nhận được mức tải thỏa đồng thời TTFT p95 ≤ 2 s và ITL p95 ≤ 100 ms "
                          "với hàng chờ ổn định. Giữ nguyên ngưỡng, không biến kết quả thử nghiệm thành cam kết vận hành.")

    parts = [
        '# LAB 22 · Serving model bằng số đo trên laptop Windows',
        'Nhóm: DragonFlame · Phạm vi: đo thực tế trên laptop hiện tại, có hỗ trợ AI chuẩn bị script và tổng hợp báo cáo.',
        f"Máy: {machine['chip']} · RAM Windows sử dụng được {machine['ram_gb']} GiB · {machine['os']} {machine['arch']} · "
        f"Python {machine['python']}. Chạy CPU, không dùng GPU; LLAMA_THREADS={machine.get('llama_threads')} trên "
        f"{machine.get('logical_cpus')} CPU logic. Model Qwen3-0.6B là model nhỏ nhất trong tier được repo hỗ trợ.",
        f"Engine: {sw['engine']}. Ngày đo: {sw['created']} (Asia/Bangkok, UTC+07).",
        '## Khuyến nghị', recommendation,
        table(['', 'Giá trị', 'Lấy từ'], [
            ['Bản quant khuyến nghị', measured + ('' if passes else ' (TRƯỢT, không ship)'), 'results/quant.json'],
            ['Số slot (-np) thử nghiệm' if not joint else 'Số slot (-np)', best['np'], 'results/sweep.json'],
            ['Knee TTFT (req/s)', num(best.get('knee_rate')), 'results/sweep.json'],
            ['Knee đồng thời TTFT và ITL (req/s)', num(best.get('joint_knee_rate')), 'results/sweep.json'],
            ['SLO ghi trước khi đo', 'TTFT p95 ≤ 2 s; ITL ≤ 100 ms', 'submission/PLAN.md'],
            ['Gate chất lượng', verdict, 'results/quant.json'],
        ]),
        'Kế hoạch, dự đoán và SLO được lưu trước khi đo trong [PLAN.md](PLAN.md); gate nằm trong [gate.json](gate.json). '
        'Không sử dụng số mẫu trong reference/ làm số đo của máy này.',
        '## 1 · KV calculator',
        'Với attention chuẩn: bytes/token = 2 (K và V) × layers × KV heads × head_dim × bytes/phần tử. '
        'Với f16, bytes/phần tử = 2. Qwen3-0.6B: 2 × 28 × 8 × 128 × 2 = 114688 B/token = 112 KiB/token. '
        'Ở context 4096: 448 MiB. Số này là KV cache, chưa gồm trọng số model và buffer tính toán.',
        table(['Config', 'Layers', 'KV heads', 'Head dim', 'B/token f16', 'MiB @4096'], [
            [r['config'], r['layers'], r['kv_heads'], r['head_dim'], int(r['bytes_per_token_f16']), num(r['mib_at_ctx_f16'], 2)] for r in kv['calc']]),
        table(['KV type', 'Context', 'Tính (MiB)', 'Server (MiB)', 'Lệch (%)'], [
            [r['cache_type'], r['ctx'], num(r['calc_mib'], 2), num(r['server_mib'], 2), num(r['diff_pct'], 2)] for r in kv['server_checks']]),
        'Server chạy với -v; bộ đọc log bỏ qua lượt fit 0 MiB và lấy cấp phát thực. Hai lần đối chiếu đều khớp trong ngưỡng 2%. '
        'KV q8_0 dùng 34/32 byte/phần tử, khác với nén trọng số Q8_0. Không áp công thức này cho hybrid/MLA; hàm hiện có từ chối các cấu hình đó.',
        '![Bộ nhớ KV](../results/kv.svg)',
        '## 2 · Thứ tự prompt',
        'Dự đoán ghi trước: A nhanh hơn vì system và tool cố định ở đầu; B/reuse 256 vẫn kém A khi timestamp đổi. '
        'Giả thuyết này dựa trên README đã đọc, không phải phát hiện độc lập. Đã đo 20 lượt/biến thể, sau một lượt warm-up riêng; '
        'cùng model Q4_K_M, -np 1, context 8192, n_predict 8, temperature 0. Token đầu được đo ở client, có cả thời gian chờ/prefill.',
        table(['Biến thể', 'Lượt', 'TTFT median (s)', 'TTFT median (ms)', 'prompt_n median', 'cache_n median'], [
            [r['variant'], len(r['turns']), num(r['ttft_median_s']), num(r['ttft_median_s'] * 1000, 0), r['prompt_n_median'], r['cache_n_median']] for r in po['runs']]),
        f"B/reuse 0 có TTFT median bằng {b['ttft_median_s']/a['ttft_median_s']:.2f}× A; "
        f"B/reuse 256 bằng {reuse['ttft_median_s']/a['ttft_median_s']:.2f}× A. "
        f"cache_n median tương ứng A/B/B256: {a['cache_n_median']}/{b['cache_n_median']}/{reuse['cache_n_median']} token. "
        "Các số này kiểm chứng giả thuyết trên đúng máy và phiên bản engine đã nêu.",
        'cache_n cho biết token dùng lại, prompt_n là token phải tính mới. '
        'Khi timestamp nằm trước khối cố định, token khác ở đầu chặn khớp prefix phía sau. '
        'cache-reuse trong phiên bản này phục vụ KV shifting khi bỏ đoạn cũ; không tự bỏ qua token mới của prompt. '
        'Không chạy trim-demo tùy chọn.',
        '![TTFT theo lượt](../results/prompt_order.svg)',
        '## 3 · Quant ladder và gate',
        f"Ngưỡng đã chốt: mean KLD ≤ {gate['max_mean_kld']}; same-top ≥ {gate['min_same_top_pct']}%; "
        f"tụt điểm Việt ≤ {gate['max_vi_drop_pts']} điểm phần trăm so với BF16. Lý do: {gate['why']} "
        f"gate.json sửa lần cuối {gate['file_edited']}; quant.json tạo {qu['created']}.",
        'Cửa 1 dùng base logits BF16 tự tạo từ data/logix/kld_text.txt, 8 chunk × 512 token cho mọi model. '
        'Cửa 3 dùng đúng 30 task LogiX tiếng Việt, temperature 0, seed 0, tối đa 32 token; chấm bằng bộ trích đáp án có sẵn. '
        'BF16 được đo cùng quy trình và chỉ định làm tham chiếu. pp512 là prefill, tg128 là decode, lặp 3 lần; '
        'bảng ghi mean ± stddev do llama-bench trả về.',
        table(['Model', 'GiB', 'tg128 tok/s ± std', 'pp512 tok/s ± std', 'Mean KLD', 'Same-top %', 'PPL Q/base', 'Việt /30', 'Tụt điểm %', 'Gate'], [
            [r['model'].removesuffix('.gguf'), num(r['size_gib']), f"{r['tg128_tok_s']:.1f} ± {r['tg128_std']:.3f}",
             f"{r['pp512_tok_s']:.1f} ± {r['pp512_std']:.3f}", num(r['kld']['mean_kld'], 6), num(r['kld']['same_top_pct'], 2),
             num(r['kld'].get('ppl_ratio'), 6), r['vi']['correct'], num(r['gate']['vi_drop_pts_vs_ref'], 2),
             'QUA' if r['gate']['pass'] else 'TRƯỢT'] for r in qu['rows']]),
    ]
    for r in qu['rows']:
        reasons = []
        if not r['gate']['door1_kld']:
            reasons.append('cửa 1 không đạt ngưỡng KLD hoặc same-top')
        if not r['gate']['door3_vi_tasks']:
            reasons.append('cửa 3 tụt điểm Việt quá ngưỡng')
        parts.append(f"- {r['model']}: {'qua cả cửa 1 và cửa 3' if not reasons else '; '.join(reasons)}.")
    bf = next(r for r in qu['rows'] if 'BF16' in r['model'])
    for r in qu['rows']:
        if r is bf:
            continue
        parts.append(f"So BF16, {r['model'].removesuffix('.gguf')}: decode {r['tg128_tok_s']/bf['tg128_tok_s']:.2f}×, "
                     f"prefill {r['pp512_tok_s']/bf['pp512_tok_s']:.2f}×. Đây là tỷ lệ quan sát trong lượt đo này; "
                     "không giả định quant luôn tăng tốc cả hai pha.")
    q4 = next(r for r in qu['rows'] if 'Q4_K_M' in r['model'])
    q8 = next(r for r in qu['rows'] if 'Q8_0' in r['model'])
    parts.append(f"Ở lượt đo CPU này, Q4 có prefill {q4['pp512_tok_s']/bf['pp512_tok_s']:.2f}× BF16, "
                 f"còn Q8 là {q8['pp512_tok_s']/bf['pp512_tok_s']:.2f}×. Vì vậy không thể khẳng định mọi quant đều "
                 "không tăng tốc prefill trên máy này. Đây là khác biệt cần báo cáo so với nhận định định hướng trong README; "
                 "chưa có đủ thí nghiệm để kết luận nguyên nhân hoặc tách ảnh hưởng nhiệt/ứng dụng nền.")
    parts += [
        'Cửa 2 (needle/context dài) chưa đo, đúng phạm vi tùy chọn của lab; chưa đủ để cam kết chất lượng context 16k/32k. '
        'Gate so sánh suy giảm do quant, không chứng minh điểm Việt tuyệt đối của model 0.6B đủ dùng thật.',
        '![Quant ladder](../results/quant.svg)',
        '## 4 · Knee',
        f"Model sweep: {sw['model']}; chọn bản có file nhỏ nhất qua gate. Open-loop Poisson (rescale cuối chuỗi về n/rate theo starter), "
        f"seed {sw['load']['seed']}, {sw['load']['n_per_rate']} request/mức; shared prefix, ignore_eos, "
        f"output {sw['load']['n_predict']} token, cùng rate cho mọi np. Warm-up hai vòng trên mọi slot và một request riêng. "
        'Context 4096 × np, nên mỗi slot có 4096 token. Không chạy đồng thời các phép đo model.',
        table(['np', 'Context tổng', 'Mức tải đã đo', 'Knee TTFT req/s', 'Knee cả TTFT/ITL req/s', 'Goodput cao nhất req/s'], [
            [c['np'], c['ctx'], len(c['points']), num(c.get('knee_rate')), num(c.get('joint_knee_rate')),
             num(max(p['goodput_rps'] or 0 for p in c['points']))] for c in sw['curves']]),
        'Tốc độ hoàn thành cao nhất quan sát được (kể cả các mức trượt SLO): ' + '; '.join(
            f"np={c['np']}: {max(p['achieved_rps'] for p in c['points']):.3f} req/s" for c in sw['curves']) +
        '. Không dùng các giá trị này thay cho goodput hoặc knee: hoàn thành được request không đồng nghĩa đáp ứng độ trễ đã hứa.',
        'Ở cùng mức tải thấp nhất, ITL p50: ' + '; '.join(
            f"np={c['np']}: {ms(c['points'][0]['itl_p50_s'])} ms" for c in sw['curves']) +
        '. KV f16 tính theo cấu hình 0.6B là 448 MiB mỗi slot (chưa gồm trọng số/buffer), nên np=1/2/4 '
        'cần 448/896/1792 MiB KV. Thêm slot có chi phí RAM và nhịp decode; lựa chọn phải tôn trọng cả hai SLO.',
        f"Ở mức {sw['curves'][0]['points'][0]['rate']:.3f} req/s, TTFT p95 tốt nhất trong ba cấu hình thuộc np={lightest['np']}: "
        f"{num(lightest['points'][0]['ttft_p95_s'])} s; ITL p95 của cấu hình này là {ms(lightest['points'][0]['itl_p95_s'])} ms. "
        "Đánh giá thêm slot vì vậy cần nhìn đồng thời cột TTFT và ITL, không chỉ so thời gian token đầu.",
        'knee_rate giữ định nghĩa starter: mức cao nhất liên tiếp còn TTFT p95 ≤ 2 s, không lỗi và hàng chờ ổn định. '
        'joint_knee_rate thêm điều kiện p95 của ITL trung bình mỗi request ≤ 100 ms; đây là kiểm tra bảo thủ cho cả hai SLO. '
        'Goodput chỉ tính request có TTFT và ITL trung bình đều đạt ngưỡng. Không lấy điểm may mắn sau lần trượt đầu làm knee.',
        table(['np', 'Rate req/s', 'TTFT p95 s', 'ITL p50 ms', 'ITL p95 ms', 'Achieved req/s', 'Goodput req/s', 'Ổn định', 'Lỗi'], [
            [c['np'], num(p['rate']), num(p['ttft_p95_s']), ms(p['itl_p50_s']), ms(p['itl_p95_s']),
             num(p['achieved_rps']), num(p['goodput_rps']), 'có' if p['stable'] else 'không', p['n_err']]
            for c in sw['curves'] for p in c['points']]),
        'Dự đoán trước đo: np=1 hoặc 2 có thể hợp CPU laptop hơn np=4. '
        f"Thực tế, np={throughput_best['np']} có tốc độ hoàn thành cao nhất quan sát được, còn np={goodput_best['np']} "
        'có goodput cao nhất trên lưới đã đo. ' + prediction_result +
        'Không nới SLO sau khi xem kết quả. Mức cao nhất còn đạt là giá trị trên lưới rate đã đo, chưa phải ngưỡng chính xác liên tục.',
        'Nếu ngay mức tải thấp nhất của một đường đã trượt, knee của đường đó là null (chưa tìm thấy trong dải đã thử), '
        'không phải 0 req/s và không chứng minh mọi mức tải thấp hơn đều thất bại. Các cụm request gần nhau trong '
        'chuỗi Poisson có thể gây chờ dù tải trung bình thấp; cần khảo sát rate thấp hơn nếu muốn tìm ngưỡng triển khai thật.',
        '![Open-loop sweep](../results/sweep.svg)',
        '## Giới hạn',
        '- Qwen3-0.6B thay model 8B của đề theo yêu cầu giảm tải. Không suy rộng điểm chất lượng hoặc tốc độ sang 8B.\n'
        '- 4 luồng CPU là cấu hình tiết kiệm tải đã chọn; không tìm tối ưu mọi số luồng hay dùng GPU. RAM trống và ứng dụng nền có thể thay đổi.\n'
        '- 3 lần lặp benchmark, 20 request/mức: p95 là giá trị thứ 19, có nhiễu; không có khoảng tin cậy hay soak test dài.\n'
        '- Cửa 1 chỉ 8 chunk × 512 token trên văn bản synthetic LogiX; 30 task Việt quá ít để đại diện mọi tình huống.\n'
        '- Tải dùng shared prefix đã warm-up. Tải prefix riêng hoặc khởi động lạnh có thể kém hơn.\n'
        '- Streaming đo theo sự kiện chứa nội dung; ghép token/chunk của HTTP và lịch chạy Windows có thể ảnh hưởng TTFT/ITL.\n'
        '- Chưa chạy needle/context dài, np=8, tải burst hay định giá; các phần này không bắt buộc. Chưa triển khai dịch vụ công khai.',
        '## Tái lập và kiểm tra',
        'Trong PowerShell tại thư mục repo: `./tools/run_lab.ps1`. Script thiết lập phiên làm việc, tải model nếu thiếu, '
        'chạy tuần tự bốn phần, sinh báo cáo và gọi `python verify.py`. Ngưỡng và kế hoạch phải có trước khi chạy; script không tự sửa gate. '
        'Chạy `python -m pytest -q tests` để kiểm tra offline (không gọi API trả phí). '
        'Lệnh engine và cấu hình máy nằm trong JSON; log thô ở results/logs/ (giữ cục bộ, được gitignore). '
        'Model, base logits và binary cũng giữ cục bộ, không đưa vào Git.',
        'Các sửa hỗ trợ Windows: nhận .exe trong LLAMA_BIN_DIR, dọn tiến trình bằng terminate/wait, ghi thông tin máy, '
        'giới hạn và ghi lại 4 luồng cho server/bench/perplexity; sweep đo ít nhất 4 mức trước khi dừng sớm và báo thêm knee cả TTFT/ITL. '
        'Test blank report dùng fixture riêng để không phụ thuộc báo cáo đã hoàn thành.',
    ]
    (ROOT / 'submission' / 'REPORT.md').write_text('\n\n'.join(parts) + '\n', encoding='utf-8')
    svgplot.bars(ROOT / 'results' / 'kv.svg',
                 [r['config'].replace('Qwen3-', '').replace('.json', '') for r in kv['calc']],
                 [{'name': 'KV f16 @4096', 'vals': [r['mib_at_ctx_f16'] for r in kv['calc']]}],
                 title='KV cache từ 5 config Qwen3, context 4096', ylabel='MiB')
    # Do not cap the axis at 5 s: overload observations can be much higher.
    svgplot.lines(ROOT / 'results' / 'sweep.svg',
                  [{'name': f"-np {c['np']}", 'pts': [(p['rate'], p['ttft_p95_s']) for p in c['points']]} for c in sw['curves']],
                  title='p95 TTFT theo tốc độ đến (open-loop, shared prefix)', xlabel='request/giây', ylabel='p95 TTFT (s)',
                  hline=(sw['slo']['ttft_p95_s'], 'SLO 2 s'))
    print('Wrote submission/REPORT.md, results/kv.svg and results/sweep.svg from measured JSON only.')


if __name__ == '__main__':
    main()
