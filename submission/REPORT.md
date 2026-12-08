# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Nguyễn Thanh Tùng - 2A202603957 · Máy: Windows 11, Intel Core Gen 11 (4 nhân / 8 luồng), RAM 16 GB, Intel Iris Xe + NVIDIA GeForce MX330 (2 GB VRAM, Vulkan) · Engine + phiên bản: llama.cpp b13043 (commit 6606b17dd, llama-server)
Model: Qwen3-0.6B (thay cho 8B của đề do giới hạn thời gian và phần cứng) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama-server với Qwen3-0.6B-Q8_0, bản duy nhất qua gate (Q4_K_M decode nhanh hơn nhưng trượt cả cửa 1 lẫn cửa 3). Bố cục prompt: khối cố định (system + 18 tool) ở đầu, đồng hồ và câu hỏi ở cuối (Layout A).

- **Theo ngưỡng TTFT p95 ≤ 2 s:** chỉ `-np 4` có knee = 0.16 req/s. `-np 1` và `-np 2` không có knee (p95 TTFT 2.37 s và 2.65 s ngay ở 0.08 req/s). Tuy nhiên tại 0.16 req/s, ITL p50 của `-np 4` là 167 ms (> 100 ms), nên goodput chỉ còn 0.026 req/s (16,7% request đạt cả 2 SLO).
- **Theo cả 2 SLO (TTFT p95 ≤ 2 s và ITL ≤ 100 ms):** `-np 1` cho goodput cao nhất, 0.130 req/s tại 0.16 req/s (83,3% đạt SLO; 91,7% ở 0.08–0.12 req/s), với ITL p50 = 42–44 ms và TTFT p50 = 0.56–0.62 s. p95 TTFT nhỉnh qua 2 s chỉ do một vài cặp request Poisson đến sát nhau.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 | `results/quant.json` |
| Số slot (-np) | 4 (theo TTFT p95 ≤ 2 s) / 1 (nếu ưu tiên goodput và ITL ≤ 100 ms) | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.16 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

- Công thức: bytes/token = 2 × layers × kv_heads × head_dim × bytes_per_element (f16: 2 B; q8_0: 34/32 B). Hàm trong `servekit/kv.py` từ chối model hybrid (linear_attention) và MLA (kv_lora_rank).
- 5 config tính ở `-c 4096`, f16:
  - Qwen3-0.6B và 1.7B (28 × 8 × 128): 114.688 B/token (448.0 MiB)
  - Qwen3-4B và 8B (36 × 8 × 128): 147.456 B/token (576.0 MiB)
  - Qwen3-14B (40 × 8 × 128): 163.840 B/token (640.0 MiB)
- Đối chiếu llama-server (Qwen3-0.6B-Q4_K_M, `-c 4096`, `-np 1`):

| Kiểu cache | Tính | Server | Lệch |
|---|---|---|---|
| f16 | 448.00 MiB | 448.0 MiB | +0.00 % |
| q8_0 | 238.00 MiB | 238.0 MiB | +0.00 % |

- Công thức khớp chính xác với số server báo.

## 2 · Thứ tự prompt

- Dự đoán trước khi đo: B chậm hơn A khoảng 8 lần, và `--cache-reuse 256` không cứu được B.
- Số đo (Qwen3-0.6B-Q4_K_M, 20 lượt/biến thể, `-np 1`, `-c 8192`):

| Biến thể | TTFT trung vị | prompt_n trung vị | cache_n trung vị |
|---|---|---|---|
| A · reuse 0 | 1977 ms | 42.5 | 2990 |
| B · reuse 0 | 19286 ms | 3018.5 | 14 |
| B · reuse 256 | 16388 ms | 3018.5 | 14 |

- B chậm hơn A khoảng 9,8 lần (19286 / 1977), khá sát dự đoán 8 lần.
- Vế dự đoán về `--cache-reuse 256` (không cứu được B) là **đúng**: cache_n vẫn là 14 và vẫn phải tính lại 3018 token. TTFT giảm từ 19,3 s xuống 16,4 s chỉ do dao động tốc độ phần cứng/nhiệt độ.
- Nguyên nhân: vòng reuse của llama.cpp chỉ bỏ qua token thừa trong cache cũ khi cắt bớt lịch sử. Token thay đổi ở đầu prompt (đồng hồ) chặn mọi khớp phía sau.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): mean KLD ≤ 0.05, trùng token đầu ≥ 90 %, tụt điểm tiếng Việt ≤ 5 điểm % so với Q8_0. Lý do: trợ lý LogiX cần trích xuất chính xác biển số, mã đơn và tính toán thời gian/tải trọng.

Đo bằng llama-bench ×3, KLD trên 8 chunk × 512 token (base logits `Qwen3-0.6B-BF16.kld`), 30 task tiếng Việt:

| Quant | Kích thước | tg128 (t/s) | pp512 (t/s) | Mean KLD | Same-top | Điểm VN | Gate |
|---|---|---|---|---|---|---|---|
| Q4_K_M | 0.37 GiB | 59.7 ± 3.2 | 537.9 ± 13.2 | 0.0575 | 85.7 % | 16/30 (53.3 %, tụt 23.3 điểm %) | TRƯỢT (cửa 1 và cửa 3) |
| Q8_0 | 0.60 GiB | 23.9 ± 4.8 | 314.5 ± 7.3 | 0.0014 | 97.4 % | 23/30 (76.7 %) | QUA |

- Decode tăng mạnh khi giảm bit (23.9 → 59.7 t/s, ~2,5 lần) vì mỗi token đọc ít trọng số hơn qua băng thông bộ nhớ.
- Prefill không đứng yên mà vẫn tăng (315 → 538 t/s) trên backend Vulkan của máy này, nhưng đánh đổi chất lượng của Q4_K_M quá lớn nên trượt gate.
- BF16 gặp lỗi `ggml_vulkan: device lost on Vulkan1` nên ladder chỉ đo Q4_K_M và Q8_0. Q8_0 làm mốc điểm tiếng Việt, `Qwen3-0.6B-BF16.kld` vẫn dùng làm base logits cho cửa 1.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Cấu hình: open-loop Poisson (burstiness = 1.0, seed = 22), shared prefix đã warm-up mọi slot (cache_n = 2986), n_predict = 32 (ignore_eos), n = 12 request/mức, rates = 0.08 / 0.12 / 0.16 / 0.24 req/s. Dự đoán trước khi đo: `-np 2` cho knee cao nhất.

| -np | Chạy một mình | Rate (req/s) | p95 TTFT | ITL p50 | Goodput (req/s) | Knee |
|---|---|---|---|---|---|---|
| 1 | TTFT 0.33 s, e2e 1.63 s | 0.08 | 2.37 s | 42 ms | 0.073 (91.7 %) | null |
| | | 0.12 | 2.87 s | 42 ms | 0.108 (91.7 %) | |
| | | 0.16 | 3.19 s | 44 ms | 0.130 (83.3 %) | |
| | | 0.24 | 20.36 s | 122 ms | 0.050 (1 timeout) | |
| 2 | TTFT 2.05 s, e2e 6.96 s | 0.08 | 2.65 s | 62 ms | 0.059 | null |
| | | 0.12 | 3.31 s | 79 ms | 0.068 | |
| | | 0.16 | 4.14 s | 108 ms | 0.026 | |
| | | 0.24 | 5.16 s | 126 ms | 0.000 | |
| 4 | TTFT 2.46 s, e2e 7.78 s | 0.08 | 1.20 s | 95 ms | 0.039 (50.0 %) | **0.16** |
| | | 0.12 | 0.88 s | 136 ms | 0.029 (25.0 %) | |
| | | 0.16 | 1.11 s | 167 ms | 0.026 (16.7 %) | |
| | | 0.24 | 6.49 s | 273 ms | 0.000 | |

- Kết quả trái dự đoán: `-np 2` không đạt knee. Khi nâng `-c` lên 8192, chi phí chia slot/bộ nhớ khiến ngay cả 1 request chạy một mình đã lên 6.96 s (TTFT 2.05 s).
- `-np 4` giữ p95 TTFT ≤ 2 s tới 0.16 req/s nhờ 4 slot đón request ngay, nhưng ITL tăng mạnh (42 ms → 62–79 ms → 95–167 ms). Goodput max vì thế giảm từ 0.130 req/s (`-np 1`) xuống 0.068 (`-np 2`) và 0.039 req/s (`-np 4`).

![Knee](../results/sweep.svg)

## Giới hạn

- **Model nhỏ hơn đề:** dùng Qwen3-0.6B thay cho 8B. Đã thử 8B ở Task 2 nhưng 1 lượt không cache mất 210 s, ước tính ~2 giờ 20 phút riêng Task 2. 8B sẽ có thời gian phục vụ lâu hơn nhiều lần và ngưỡng tràn VRAM/RAM khác hẳn.
- **Số mẫu nhỏ ở Task 4:** n = 12 request/mức thay vì 20. Với 12 mẫu, p95 thực chất là giá trị lớn nhất, nên nhạy với 1 lần đến ngẫu nhiên bị dồn.
- **Phần cứng và số lần lặp:** laptop mỏng nhẹ chạy Vulkan trên iGPU/MX330 2 GB dễ bị throttling. llama-bench chỉ lặp 3 lần, tg128 biến thiên ± 4.8 t/s ở Q8_0.
- **Phạm vi kiểm định Task 3:** chỉ 8 chunk × 512 token KLD và 30 câu tiếng Việt LogiX. Không đo được BF16 trong ladder (lỗi Vulkan device lost) nên so điểm tiếng Việt với Q8_0. Chưa đo cửa 2 (needle-in-a-haystack context dài).