# edardca-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) cơ chế
**EDAR + Decision Complementarity Audit (DCA)**: hợp nhất điểm
(anchor + các chính sách phụ) dưới ngân sách false-release, và kiểm
toán xem lợi ích hợp nhất thật sự đến từ đâu — lấy cảm hứng từ
paper *Evidence-Driven AI Decision-Making Under Uncertainty*
(arXiv:2612.40569, nộp 24/12/2026,
https://arxiv.org/abs/2612.40569).

> **Phạm vi trung thực:** lab này chỉ đọc abstract của paper. Nó
> **không** tái lập AIT-ADS, 24 fold phát triển / 48 fold replication,
> tám kịch bản an ninh mạng hay số liệu của tác giả (ở ngân sách
> 1,0 FA/h hợp nhất credit 221/330 so anchor 220/330, precision
> 90,34% → 87,97%, FA/h 0,07893 → 0,10222, chỉ 2/44 credit bổ sung
> cho recall 80% nằm trong complement pool, bounded review không
> thêm credit ròng). Lab tự hình thức hoá câu hỏi kiểm toán ở quy mô
> nhỏ nhất giải được exact: **khi mọi chính sách cùng tiêu một ngân
> sách FA, bao nhiêu lợi ích hợp nhất là bổ trợ được chuyển hoá, bao
> nhiêu là fusion-only, bao nhiêu credit anchor bị hợp nhất làm
> regress, và bao nhiêu bổ trợ không bao giờ được chuyển hoá?**

## Mô hình

- Mỗi cảnh báo có cường độ giai đoạn ẩn `g ∈ {0,1,2,3}`, phân phối
  phụ thuộc nhãn thật `y` (giai đoạn đã map hay không). Điểm anchor
  `a = g + ea` nhiễu nhỏ `(1/8, 3/4, 1/8)`; ba điểm phụ
  `b_i = g + eb_i` nhiễu lớn hơn `(1/4, 1/2, 1/4)`. Chung `g` tạo
  tương quan làm bổ trợ khan hiếm: chính sách phụ chủ yếu bắt đúng
  cái anchor đã bắt. Prevalence mặc định 1/4, 552 loại cảnh báo.
- Chính sách là một **xếp hạng**. Dưới ngân sách khối lượng FP
  `1/20` (= 1,0 FA/h ở 20 cảnh báo/giờ), chính sách release các
  nhóm điểm từ trên xuống, **chia phân số nhóm làm cạn ngân sách**
  (tie-break ngẫu nhiên), nên mọi chính sách tiêu đúng cùng FA và
  so sánh là so sánh xếp hạng thuần. Có biến thể ngưỡng cứng
  (strict) để định giá tính rời rạc mà chia phân số che đi.
- **DCA exact**: với membership phân số `A` (anchor), `U` (phụ
  standalone tốt nhất), `F` (fusion) trên từng cảnh báo dương:
  `converted = max(0, min(F,U)−A)`, `fusion_only = max(0, F−max(A,U))`,
  `regression = max(0, A−F)`, `unconverted = max(0, U−max(A,F))`,
  `pool = max(0, U−A)`. Hai đẳng thức đúng tuyệt đối:
  `F−A = converted + fusion_only − regression` và
  `pool = converted + unconverted` (kiểm chứng trong test/benchmark).
- Thêm: trần recall nếu chuyển hoá hết pool, pool so nhu cầu credit
  cho recall 80%, căn chỉnh điểm theo kịch bản (scenario alignment),
  ngưỡng validation chuyển sang test trôi phân phối, bounded review
  hai phía, oracle Neyman–Pearson (LR) và DP knapsack không chia nhỏ.

## Phát hiện chính (số exact từ `benchmarks/run.py`, 10 bảng, ~5 giây)

- **Hợp nhất thắng nhưng gần trần oracle, và phần thắng ròng nhỏ hơn
  nhiều so với dòng chảy hai chiều**: ở 1,0 FA/h anchor recall
  0,2328, phụ standalone 0,2146, fusion `w=1/2` 0,2643, oracle LR
  0,2663. DCA: net `+0,0079` = converted `0,0183` + fusion-only
  `0,0044` − regression `0,0147`. Regression ăn gần hai phần ba
  converted — chỉ nhìn net sẽ không thấy hợp nhất vừa cứu vừa làm
  mất credit ở quy mô gấp đôi lợi ích ròng.
- **Complement pool không đủ cho mục tiêu recall, ở mọi ngân sách**:
  trần recall nếu chuyển hoá 100% pool là 0,4129 ở 1,0 FA/h (anchor
  0,2328, fusion đạt 0,2643); pool chỉ bằng 0,3175 nhu cầu credit
  cho recall 80%. Ngân sách FA gấp bốn (4,0 FA/h) trần vẫn 0,7640
  < 0,80, pool/needed 0,8012. Census 81 ô (nhiễu phụ × prevalence ×
  ngân sách × `w`): fusion thắng anchor 81/81, nhưng pool <
  needed-80% ở **81/81** và unconverted > converted ở 71/81. Bổ trợ
  có thật nhưng không phải đường tới recall cao — đúng tinh thần
  cảnh báo của paper, ở đây chứng minh được bằng số học.
- **Tăng `w` chuyển hoá thêm nhưng regression tăng nhanh hơn**:
  `w=1/16..1/2` cùng một xếp hạng (cao nguyên rời rạc, net 0,0079);
  `w=2` net đỉnh 0,0082 (converted 0,0226, regression 0,0187);
  `w=8` converted 0,0253 nhưng regression 0,0233, net tụt 0,0072.
  Fusion-only gần như không đổi (0,0044) — hợp nhất tuyến tính hầu
  như không tạo credit mà không standalone nào có.
- **Một phần "lợi ích hợp nhất" dưới ngưỡng cứng chỉ là độ mịn
  tie-break**: anchor ngưỡng cứng recall sụp 0,0500 (nhóm hoà
  `a=3` quá lớn so ngân sách) trong khi chia phân số cho 0,2328;
  fusion ngưỡng cứng 0,2475 gần bản phân số 0,2643. So fusion-ngưỡng
  với anchor-ngưỡng sẽ thổi phồng lợi ích lên ~5 lần so với so sánh
  cùng ngân sách công bằng.
- **Thêm chính sách phụ thổi phồng pool nhanh hơn lợi ích**:
  `n_aux` 1 → 5: pool 0,0212 → 0,0578, unconverted 0,0126 → 0,0375,
  nhưng net chỉ 0,0053 → 0,0084 và recall fusion 0,2540 → 0,2663.
  Kiểm toán đếm pool mà không đếm chuyển hoá sẽ kết luận sai rằng
  càng nhiều chính sách phụ càng nhiều cơ hội. Phụ càng nhiễu pool
  càng lớn (0,0254 → 0,0506) trong khi recall fusion giảm
  (0,2667 → 0,2589): pool lớn có thể chỉ là nhiễu bắt trúng khác chỗ.
- **Anchor hoàn hảo thì pool vẫn dương mà net đúng 0**: anchor không
  nhiễu (`ea=0`) recall 0,2667 = fusion, pool 0,0373 — toàn bộ
  converted + fusion-only bị regression triệt tiêu exact. Pool dương
  không chứng minh được hợp nhất có ích.
- **Anchor-preferred chỉ có tác dụng nếu dải rescue phủ đúng biên
  ngân sách**: band `[3,4)` trùng fusion đầy đủ (0,2643), band
  `[2,3)` trùng anchor (0,2328) vì nhóm biên ở ngân sách này là
  `a=3`. Bảo vệ đỉnh điểm không quan trọng; vị trí cắt mới quan trọng.
- **Lạm phát điểm theo kịch bản dồn FA vào một kịch bản**: scenario 1
  cộng +1 điểm chiếm FP 0,0443/0,0500 (88,5%) của anchor thô;
  căn chỉnh (trừ offset) nâng fusion recall 0,2339 → 0,2559, anchor
  0,2276 → 0,2328. Fusion thô (0,2339) gần như không hơn anchor đã
  căn chỉnh — hợp nhất không thay được căn chỉnh.
- **Ngưỡng validation vỡ ngân sách FA khi prevalence giảm, và
  recall không báo động**: ngưỡng chốt ở 1,0 FA/h (thực tế 0,9316);
  prevalence 1/4 → 1/10 đẩy FA/h lên 1,1180, âm tính "nóng" hơn đẩy
  lên 1,8604, trong khi recall giữ nguyên 0,2475 ở cả hai. Ngược
  lại điểm suy giảm (phụ/anchor nhiễu hơn) làm FA/h giảm dưới ngân
  sách nhưng recall tụt 0,2475 → 0,2360/0,2324. Ngân sách FA/h là
  thuộc tính của dòng cảnh báo, không phải của ngưỡng.
- **Bounded review phía đã-release không thêm credit — exact**:
  review 1/50 cảnh báo đã release với reviewer hoàn hảo: TP không
  đổi 0,0661, FP 0,0500 → 0,0413, precision 0,5693 → 0,6157. Review
  phía chưa-release ngay dưới biên mới thêm credit (TP → 0,0771,
  recall 0,3086, FP giữ nguyên), tuyến tính theo độ chính xác `q`
  của reviewer. "Review không thêm credit ròng" là hệ quả của việc
  review hàng đợi đã release, không phải giới hạn của review.
- **DP không chia nhỏ**: ở ngân sách FP 11, DP oracle TP=21 thắng
  greedy theo tỉ lệ TP/FP (20) — xếp hạng + lấy nguyên khối mất
  credit ở biên ngân sách ngay cả khi thứ tự đúng.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 25 test
python3 -m benchmarks.run                  # 10 bảng
```

Thư viện chuẩn thuần, Python 3.10+.

## English summary

Exact `Fraction` miniature of EDAR / Decision Complementarity Audit
(arXiv:2612.40569, abstract only; no AIT-ADS reproduction). Alerts
carry a latent stage strength; an anchor score and three noisier
auxiliary scores share it, so complementarity is scarce by
construction. Every policy spends exactly the same false-release
budget via fractional tie splitting, making comparisons pure ranking
comparisons, and the DCA decomposition
`net = converted + fusion_only − regression`,
`pool = converted + unconverted` holds exactly. Findings: fusion
beats the anchor in 81/81 census cells yet the complement pool is
below the credit needed for 80% recall in 81/81 (ceiling recall
0.4129 at 1 FA/h); regression eats about two thirds of converted
credit; more auxiliaries inflate the pool far faster than the net
gain; a noiseless anchor leaves a positive pool with exactly zero
net gain; strict-threshold comparisons inflate fusion's gain ~5×
through tie-break granularity; scenario alignment beats raw fusion;
a validation threshold breaches its FA/h budget when prevalence
drops while recall stays flat; and bounded review of the released
queue adds exactly zero credit — only reviewing the unreleased
margin does.

## Giấy phép

MIT — xem `LICENSE`.
