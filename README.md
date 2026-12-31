# Nhận biết cảm xúc và hành vi tài xế từ khung xương (TriSkel)

Báo cáo cuối kỳ và mã nguồn, môn SC102 – Phương pháp nghiên cứu khoa học.
Nhóm: Nguyễn Trọng Tiến, Lê Tiến Bình, Hoàng Minh Anh, Trần Nguyên Khánh.

- **Báo cáo:** [tiếng Việt](report/report_vi.pdf) · [tiếng Anh](report/report_en.pdf)
- **Slide:** [PDF](slides/slides_vi.pdf) · [PowerPoint](slides/slides_vi.pptx)
- **Kết quả đầy đủ:** [results/summary.md](results/summary.md)
- **Trọng số đã huấn luyện:** [Releases, bản v1.0](https://github.com/nttien255/SC102-Driver-Emotion-Behavior/releases/tag/v1.0)

## Bài toán

Đầu vào là khung xương của một clip dài khoảng 3 giây (bộ dữ liệu AIDE, 2.898 clip). Đầu ra là hai nhãn:

- **Cảm xúc** (5 lớp): Anxiety, Peace, Weariness, Happiness, Anger.
- **Hành vi** (7 lớp): Normal Driving, Looking Around, Making Phone, Talking, Body Movement, Smoking, Dozing Off.

Nghiên cứu có hai phần:

1. **Cách chia dữ liệu VG-4cam.** Trên cách chia chính thức của AIDE, 65,2% clip kiểm tra có đoạn cùng video trong tập huấn luyện. VG-4cam gom clip thành 607 nhóm video rồi chia nguyên nhóm vào 5 phần, và không còn phát hiện trường hợp lẫn video nào.
2. **Mô hình TriSkel.** TriSkel ghép ba mô hình khung xương: cây tăng cường (HGB), hồi quy logistic (LR) và mạng đồ thị đa nhiệm (UbH-GCN-MT). Xác suất của mỗi mô hình được chia cho tần suất lớp trong phần huấn luyện, rồi lấy trung bình đều.

## Kết quả chính

macro-F1 (%):

| Mô hình | Official, cảm xúc | Official, hành vi | VG-4cam, cảm xúc | VG-4cam, hành vi |
| --- | ---: | ---: | ---: | ---: |
| Lớp đông nhất | 14,9 | 8,3 | 14,9 | 8,6 |
| LR | 39,9 | 59,3 | 25,7 | 40,7 |
| RF | 56,3 | 57,3 | 21,9 | 40,0 |
| HGB | 58,9 | 58,9 | 25,6 | 44,5 |
| UbH-GCN | 59,4 | 62,0 | 26,5 | 44,4 |
| HGB + hiệu chỉnh | 61,7 | 62,3 | 28,4 | 47,4 |
| UbH-GCN-MT | 61,0 | 62,9 | 25,1 | 42,2 |
| **TriSkel** | 61,6 | 69,0 | **30,8** | **50,1** |

- Mọi mô hình giảm mạnh khi clip kiểm tra không còn cùng video với clip huấn luyện.
- Với hành vi, TriSkel hơn HGB 5,6 điểm (khoảng tin cậy 95%: [+2,6; +8,9]), và lặp lại ở hai cách chia đối chiếu.
- Khoảng một nửa mức tăng đó đến từ bước hiệu chỉnh tần suất lớp. So với HGB cũng được hiệu chỉnh, TriSkel chỉ hơn rõ trên VG-4cam (+2,7 [+0,3; +5,1]).

## Cấu trúc

```
report/             báo cáo (PDF và LaTeX, tiếng Việt và tiếng Anh)
slides/             slide trình bày (PowerPoint và PDF)
triskel/            thư viện
  config.py           đường dẫn, tên lớp, tên cách chia
  data.py             đọc annotation, nhãn, cách chia
  features.py         196 đặc trưng cơ bản + 48 đặc trưng tay–đầu; chuỗi khớp cho mạng đồ thị
  classical.py        LR, RF, HGB; trọng số theo nhóm video và lớp; tần suất lớp
  graph_net.py        UbH-GCN, UbH-GCN-MT, hàm mất mát BLV, vòng huấn luyện
  fusion.py           hiệu chỉnh theo tần suất lớp và ghép
  video_groups.py     tìm clip cùng video, dựng nhóm và năm phần
  evaluate.py         macro-F1, Accuracy, bootstrap theo nhóm video
  predictions.py      đọc, ghi xác suất dự đoán
scripts/            các bước chạy, đánh số theo thứ tự
splits/             nhãn và các cách chia dữ liệu
predictions/        xác suất của từng mô hình trên từng cách chia (CSV)
results/            bảng kết quả, sinh bởi scripts/5_evaluate.py
third_party/UbH-GCN mã gốc của mạng UbH-GCN, giấy phép MIT
```

Báo cáo gọi thư mục mã nguồn là `submission/`; trong repo này đó là thư mục gốc.

## Chạy mã nguồn

| Muốn làm gì | Cần tải thêm | GPU |
| --- | --- | --- |
| [A. Tính lại các bảng trong báo cáo](#a-tính-lại-các-bảng-trong-báo-cáo) | không | không |
| [B. Dự đoán bằng mô hình đã huấn luyện](#b-dự-đoán-bằng-mô-hình-đã-huấn-luyện) | phần `.010` của AIDE (13,4 GB) và trọng số (375 MB) | không |
| [C. Huấn luyện lại từ đầu](#c-huấn-luyện-lại-từ-đầu) | phần `.010` của AIDE; đủ 10 phần nếu muốn dựng lại nhóm video | có, cho mạng đồ thị |

### Cài đặt

Cần Python 3.12 và Git. Tải mã nguồn rồi tạo môi trường ảo:

```powershell
git clone https://github.com/nttien255/SC102-Driver-Emotion-Behavior.git
cd SC102-Driver-Emotion-Behavior
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

Trên Linux hoặc macOS, thay hai dòng cuối bằng `python3.12 -m venv .venv` và `source .venv/bin/activate`. Mọi lệnh dưới đây chạy ở thư mục gốc của repo.

### A. Tính lại các bảng trong báo cáo

Xác suất dự đoán của mọi mô hình đã có trong `predictions/`, nên không cần dữ liệu AIDE:

```
pip install numpy scikit-learn
python scripts/5_evaluate.py
```

Lệnh chạy dưới một phút, ghi `results/summary.md` và `results/summary.json`. Phần đầu của `summary.md` là Bảng 7, 8, 10 và 11 của báo cáo, cùng thứ tự dòng.

### Tải dữ liệu AIDE (cho B và C)

Repo này không chứa dữ liệu AIDE. Tải từ link do tác giả công bố trong [kho AIDE](https://github.com/ydk122024/AIDE):

- [Dropbox](https://www.dropbox.com/scl/fo/fib67gt6x9n4lzv79apuv/h?rlkey=4rbqg5mn1wyjfyoolk4vba3zx&dl=0)
- [Baidu Netdisk](https://pan.baidu.com/s/12xKtz_cka8TkkeKheX1LCg?pwd=1wi2)

Tác giả chỉ cho dùng AIDE vào mục đích nghiên cứu phi thương mại và giáo dục.

AIDE là một file zip khoảng 216 GB cắt thành 10 phần, `AIDE_Dataset.zip.001` đến `.010`. Chọn một trong hai cách:

- **Chỉ khung xương và nhãn (đủ cho B và C, trừ bước 2).** Tải riêng `AIDE_Dataset.zip.010` (13,4 GB), phần này chứa toàn bộ thư mục `annotation/`. Giải nén vào `data/` (3,1 GB), với `D:\AIDE` là thư mục chứa file vừa tải:

  ```
  python scripts/0_extract_aide.py D:\AIDE data
  ```

- **Cả ảnh bốn camera (cho bước 2).** Tải đủ 10 phần vào một thư mục, mở `AIDE_Dataset.zip.001` bằng 7-Zip rồi giải nén. Nên có ít nhất 450 GB trống để chứa cả file tải về lẫn ảnh.

Mã nguồn mặc định đọc `data/AIDE_Dataset/`. Nếu để dữ liệu ở chỗ khác, đặt biến `AIDE_ROOT` trỏ tới thư mục `AIDE_Dataset` (thư mục chứa `annotation/`):

```powershell
$env:AIDE_ROOT = "D:\AIDE\AIDE_Dataset"
```

```bash
export AIDE_ROOT=/duong/dan/AIDE_Dataset
```

### B. Dự đoán bằng mô hình đã huấn luyện

1. Cài các gói: `pip install -r requirements.txt`.
2. Tải `weights_VG-4cam.zip` ở [Releases](https://github.com/nttien255/SC102-Driver-Emotion-Behavior/releases/tag/v1.0) và giải nén ở thư mục gốc của repo để có `weights/VG-4cam/`. Đây là trọng số của đúng những lần huấn luyện cho ra số trong báo cáo.
3. Tải khung xương AIDE như trên.
4. Chạy:

```
python scripts/6_predict.py --clip 690 1141     # cảm xúc và hành vi của hai clip, vài giây

python scripts/1_prepare_features.py            # khoảng 3 phút
python scripts/6_predict.py --check             # dự đoán lại mọi clip kiểm tra, so với predictions/
```

| File trong `weights/VG-4cam/` | Mô hình | Số file |
| --- | --- | ---: |
| `TriSkel-HGB_*`, `TriSkel-LR_*`, `UbH-GCN-MT_*` | ba thành phần của TriSkel | 10 + 10 + 30 |
| `UbH-GCN_*`, `HGB_*`, `LR_*` | mô hình mốc | 30 + 10 + 10 |

Mỗi nhiệm vụ có một file cho mỗi vòng (`fold0` là Vòng 1 trong báo cáo); mạng đồ thị có thêm ba lần chạy (`seed1`–`seed3`). RF không có file, huấn luyện lại bằng bước 4.

### C. Huấn luyện lại từ đầu

Mạng đồ thị cần GPU NVIDIA (đã chạy trên RTX 3050 Laptop 4 GB). Cài bản PyTorch có CUDA theo hướng dẫn ở <https://pytorch.org/get-started/locally/>, rồi `pip install -r requirements.txt`. Sau khi có dữ liệu AIDE, chạy lần lượt:

| Bước | Lệnh | Việc làm | Cần từ AIDE | Thời gian |
| --- | --- | --- | --- | --- |
| 1 | `python scripts/1_prepare_features.py` | Khung xương → 244 đặc trưng và chuỗi 16 × 14 khớp | `annotation/` | ~3 phút |
| 2 | `python scripts/2_build_video_groups.py --split VG-4cam` | Ảnh bốn camera → nhóm video và năm phần; so với file trong `splits/` | ảnh bốn camera | tùy ổ đĩa |
| 3 | `python scripts/3_train_graph_network.py --model UbH-GCN-MT --split VG-4cam` | Huấn luyện mạng đồ thị, 5 vòng × 3 lần | không (dùng kết quả bước 1) | ~6 phút mỗi lần |
| 4 | `python scripts/4_train_classical_models.py` | LR, RF, HGB và hai thành phần của TriSkel | không (dùng kết quả bước 1) | ~15 phút với 7 tiến trình |
| 5 | `python scripts/5_evaluate.py` | Ghép TriSkel, tính các bảng của báo cáo | không | < 1 phút |
| 6 | `python scripts/6_predict.py --clip 690 1141` | Dự đoán vài clip bằng trọng số vừa huấn luyện hoặc tải về | `annotation/` | vài giây |

- Bước 2 có thể bỏ qua vì nhóm video đã có trong `splits/`.
- Bước 3 lặp lại với `--model UbH-GCN` để có mô hình mốc, và với từng cách chia.
- Bước 3 và 4 ghi đè xác suất trong `predictions/` và lưu trọng số vào `weights/`; thêm `--out` và `--weights` để ghi ra chỗ khác.
- File trung gian ghi vào `cache/`, đổi bằng biến môi trường `TRISKEL_CACHE`.

## Bốn cách chia dữ liệu

| Tên | Đơn vị chia | Vai trò |
| --- | --- | --- |
| Official | từng clip, ngẫu nhiên (của tác giả AIDE) | so với bài gốc |
| **VG-4cam** | nhóm video suy ra từ bốn camera, 5 phần | **cách chia chính** |
| VG-2cam | nhóm video suy ra từ hai camera | đối chiếu |
| VG-2cam-93 | như VG-2cam, ngưỡng cao hơn | đối chiếu |

`splits/<tên>.json` ghi nhóm video và phần của từng clip; `val_groups` là các nhóm dùng làm val ở mỗi vòng. Cách chia Official nằm ở cột `official` của `splits/labels.csv`.

## Biên dịch báo cáo

Trong thư mục `report/`, thay `report_vi` bằng `report_en` để có bản tiếng Anh:

```
xelatex report_vi
bibtex report_vi
xelatex report_vi
xelatex report_vi
```

Cần các font Times New Roman, Arial và Consolas.

## Ghi chú

- AIDE không công bố mã người lái, nên kết luận chỉ áp dụng cho đoạn video chưa thấy, không phải tài xế chưa thấy.
- `predictions/UbH-GCN_Official.csv` chỉ lưu câu trả lời (0 hoặc 1), không lưu xác suất. File này đủ để tính mọi chỉ số vì UbH-GCN trên Official chỉ dùng làm baseline.
- Mạng đồ thị có yếu tố ngẫu nhiên. Trên cùng máy, chạy lại cho đúng kết quả đã lưu; trên GPU hoặc phiên bản PyTorch khác có thể lệch nhẹ.
- LR dừng theo ngưỡng sai số, nên số luồng CPU khác nhau làm macro-F1 của LR và TriSkel lệch tối đa khoảng 0,1 điểm. HGB và RF không bị ảnh hưởng.
- Repo không chứa dữ liệu gốc của AIDE, trừ vài hình minh hoạ trong báo cáo (khung xương và ảnh thu nhỏ của camera trước xe). `splits/labels.csv` chỉ có mã clip và nhãn.
- UbH-GCN: Wu và cộng sự, ECCV 2024, <https://github.com/jerry-wjh/UbH-GCN>.
