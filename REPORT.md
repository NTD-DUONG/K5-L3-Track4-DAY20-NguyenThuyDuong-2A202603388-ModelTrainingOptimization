# Nguyễn Thùy Dương · Lab N20

## 1. Bài toán và dữ liệu

Mô hình YOLO26n phát hiện vị trí ổ gà trong ảnh với một lớp `Pothole-Detection`. Thí nghiệm dùng lại [bộ dữ liệu Roboflow của Day 18](https://universe.roboflow.com/trial-tkcd2/pothole-detection-1-80-20/dataset/1), giấy phép CC BY 4.0. Ba tập được giữ theo bản xuất Day 18, gồm 100 ảnh train, 13 ảnh val và 12 ảnh test. Nguồn video hoặc buổi chụp của từng ảnh còn cần đối chiếu để đánh giá rủi ro rò rỉ giữa các tập. Với ứng dụng hỗ trợ khảo sát mặt đường, bỏ sót ổ gà có thể khiến một vị trí cần kiểm tra bị bỏ qua, nên báo cáo theo dõi recall cùng với mAP50–95.

## 2. Baseline

`base_s0` dùng `yolo26n.pt`, 30 epoch, ảnh 640, batch 16 và AdamW với LR cấu hình 0.002. Trên biểu đồ LR thực tế, nhóm tham số `pg0` đạt đỉnh khoảng 0.0018 sau warmup rồi giảm theo lịch tuyến tính. Lượt huấn luyện mất 1.44 phút trên Tesla T4 của Colab. Kết quả trên val là mAP50–95 0.3487 và recall 0.6000. Lệnh tái lập nằm ở mục 9.

## 3. Chẩn đoán

![Ảnh validation của base_s0, nhãn thật ở nửa trái và dự đoán ở nửa phải](figures/download.png)

Hàng và cột được đếm riêng trong mỗi nửa của ảnh ghép, từ trên xuống và từ trái sang phải.

1. **Bỏ sót ở hàng 1, cột 3.** Nhãn bao quanh vùng mặt đường vỡ rộng ở giữa ảnh. Dự đoán thiếu khung tại vùng đó.
2. **Bỏ sót ở hàng 1, cột 4.** Nhãn bao quanh ổ gà ở ranh giới giữa vùng nắng và vùng bóng râm. Dự đoán thiếu khung tại vị trí này. Ví dụ này gợi ý thử tăng biến thiên độ sáng bằng HSV.
3. **Dự đoán thừa so với nhãn ở hàng 4, cột 2.** Mô hình vẽ các khung trên mặt đường ở nửa phải của ô ảnh. Ô ảnh nhãn tương ứng không có khung, nên cần đối chiếu ảnh gốc trước khi kết luận đây là báo nhầm hay thiếu nhãn.

Ở `base_s0`, box loss trên train và val đều có xu hướng giảm, dù dao động giữa các epoch. mAP50–95 trên val giảm từ khoảng 0.29 ở epoch 10 xuống khoảng 0.12 ở epoch 17, rồi phục hồi lên khoảng 0.35 vào cuối lượt train. Val loss cũng giảm về cuối, nên biểu đồ chưa cho thấy dấu hiệu overfit rõ ràng. mAP vẫn tăng trong những epoch cuối, cho thấy mô hình có thể chưa hội tụ ở ngân sách 30 epoch.

Learning rate của nhóm tham số `pg0` đạt đỉnh khoảng 0.0018 sau warmup rồi giảm dần. Giả thuyết cần kiểm tra là giữ LR ổn định lâu hơn rồi giảm ở cuối bằng WSD có thể cải thiện mAP50–95 trên val với cùng ngân sách 30 epoch.

![Đường cong huấn luyện và validation của baseline seed 0](runs/base_s0/n20_curves.png)

## 4. Thí nghiệm

| Run     | Thay đổi so với baseline                                                            | Giả thuyết kiểm                                           | mAP50–95 trên val | Recall trên val | Phút | Kết luận                             |
| ------- | ----------------------------------------------------------------------------------- | --------------------------------------------------------- | ----------------: | --------------: | ---: | ------------------------------------ |
| base_s0 | —                                                                                   | —                                                         |            0.3487 |          0.6000 | 1.44 | Mốc so sánh ở seed 0.                |
| wsd_s0  | Lịch LR WSD, pha giảm cuối chiếm 20%                                                | Giữ LR ổn định lâu hơn có thể cải thiện mAP               |            0.3528 |          0.4000 | 1.48 | mAP tăng 0.0041, recall giảm 0.2000. |
| hsv_s0  | Tăng biến thiên độ sáng (`hsv_v=0.6`)                                               | Biến thiên độ sáng có thể giúp mô hình tổng quát tốt hơn  |            0.4256 |          0.4667 | 1.49 | mAP tăng 0.0769, recall giảm 0.1333. |
| lpft_s0 | Đóng băng 10 lớp đầu trong 10 epoch, rồi mở toàn bộ và giảm LR cho 20 epoch còn lại | Giữ đặc trưng pretrained lúc đầu có thể cải thiện kết quả |            0.3187 |          0.5333 | 1.58 | mAP giảm 0.0300, recall giảm 0.0667. |
| base_s1 | —                                                                                   | Baseline ở seed 1                                         |            0.3800 |          0.7271 | 1.49 | Mốc so sánh ở seed 1.                |
| hsv_s1  | Tăng biến thiên độ sáng (`hsv_v=0.6`)                                               | Kiểm tra kết quả HSV ở seed 1                             |            0.3178 |          0.4667 | 1.49 | mAP giảm 0.0622, recall giảm 0.2605. |

![So sánh kết quả validation của các cấu hình ở seed 0](runs/val_bars.png)

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: hsv

| Metric trên val | Seed 0 (HSV − baseline) | Seed 1 (HSV − baseline) | Trung bình |     Khoảng min–max |
| --------------- | ----------------------: | ----------------------: | ---------: | -----------------: |
| mAP50–95        |                 +0.0769 |                 −0.0622 |    +0.0073 | [−0.0622, +0.0769] |
| Recall          |                 −0.1333 |                 −0.2605 |    −0.1969 | [−0.2605, −0.1333] |

HSV được chọn để xác nhận vì đạt mAP50–95 cao nhất ở seed 0. Chênh lệch mAP đổi dấu ở seed 1, nên chưa đủ bằng chứng cho thấy HSV cải thiện mAP. Recall giảm ở cả hai cặp quan sát được. Với hai seed, khoảng min–max mô tả độ dao động của các lượt đã chạy. Notebook chọn `hsv_s0` để đánh giá test cho kỹ thuật đã chốt trên val.

## 6. Ngưỡng

Notebook chọn ngưỡng confidence 0.6206 cho `hsv_s0` bằng cách tối đa hóa F1 trên val. Theo `threshold.json`, tại ngưỡng này precision là 0.7721 và recall là 0.4667, tương ứng F1 khoảng 0.58. Ở điểm gần ngưỡng mặc định 0.25, precision là 0.4144 và recall là 0.6139. Ngưỡng 0.6206 giảm tỷ lệ báo nhầm trong số các dự đoán nhưng bỏ sót nhiều ổ gà hơn. Với đội khảo sát ưu tiên hạn chế bỏ sót, nên cân nhắc một ngưỡng thấp hơn dựa trên mục tiêu recall trên val.

![Precision, recall và F1 theo ngưỡng trên validation](runs/hsv_s0/threshold.png)

## 7. Test (một lần)

Đo **1 lần** trên test theo [`TEST_LOG.txt`](runs/TEST_LOG.txt), với `hsv_s0` và ngưỡng 0.6206 đã chọn trên val. Test đạt mAP50–95 0.2530, mAP50 0.5770, precision 0.8712 và recall 0.2857. So với val của cùng run, mAP50–95 giảm khoảng 0.1726 và recall tại ngưỡng đã chốt giảm khoảng 0.1810. Test chỉ có 12 ảnh, nên kết quả nhạy với từng dự đoán và chưa đủ để xác định nguyên nhân của chênh lệch.

## 8. Hạn chế và bước tiếp

Val có 13 ảnh và được dùng cho cả chọn kỹ thuật lẫn chọn ngưỡng, nên kết quả dễ dao động và có thể lạc quan. So sánh chỉ có hai seed, còn nguồn chụp giữa các tập cần được kiểm tra thêm. Nếu có 500 ảnh có nhãn, ưu tiên bổ sung nhiều tuyến đường, điều kiện ánh sáng và kích thước ổ gà, rồi chia tập theo tuyến hoặc buổi chụp. Nếu có thêm thời gian GPU, chạy thêm seed ghép cặp và kiểm tra lịch huấn luyện dài hơn trên val.

## 9. Cách chạy lại

Mở [notebook của lab](notebooks/n20_colab.ipynb) trên Colab với Tesla T4. Lượt chạy ghi nhận Python 3.13.16, PyTorch 2.14.1+cu130 và Ultralytics 8.4.226. Chạy ô đầu để clone fork và cài `requirements.txt`. Tải [`pothole.zip` từ fork Day 18](https://raw.githubusercontent.com/NTD-DUONG/K5-L3-Track4-DAY18-NguyenThuyDuong-2A202603388-2DPerceptionVisionApp/main/pothole.zip) và giải nén. Trong `data.yaml` của bản giải nén, bỏ `../` ở ba đường dẫn `train/images`, `valid/images` và `test/images` để chúng trỏ vào các thư mục cạnh YAML.

Trong ô chuẩn bị dữ liệu, đặt `SOURCE` thành đường dẫn tới YAML đã sửa, `DATASET_NAME = "pothole"` và `KEEP_SPLITS = True`. Giữ `COMMON` mặc định gồm 30 epoch, 640 px, batch 16, AdamW và `lr0=0.002`. Chạy baseline seed 0, ô chẩn đoán và ba kỹ thuật seed 0. Nhập `hsv` ở phần Chứng minh và chạy các ô kế tiếp để tái lập `base_s1`, `hsv_s1`, bảng so sánh và ngưỡng F1. Kết quả test của lượt đã nộp được lưu trong [`eval_test.json`](runs/hsv_s0/eval_test.json). Khi kiểm hồ sơ trên Windows, dùng `& .\.venv\Scripts\python.exe -X utf8 verify.py`.
