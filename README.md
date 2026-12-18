# Temporal CNN을 이용한 하체 운동 3종 분류

**GitHub 제출용 · 원본 모델 + 처음부터 재학습 모두 지원** · **Squat / Lunge / Hip Hinge** · **Python 3.13.5 (재현 검증 환경)**

이 저장소는 **원본 키포인트 21개**, **최종 학습된 Temporal CNN 모델 `checkpoints/temporal_cnn/best.pth`**, **평가 증빙 `results/`**를 포함합니다. 원본/데모 영상 및 학습용으로 생성되는 `.npy` 배열은 포함하지 않습니다. 따라서 ① 제출 모델을 바로 확인하거나 ② **NPZ → 데이터 생성 → Temporal CNN 재학습 → 검증/테스트 평가** 전체 과정을 다시 실행할 수 있습니다.

> **체크포인트 주의:** `python run_pipeline.py`를 실행하면 `best.pth`가 **새로 학습한 모델로 덮어써집니다.** 실행 직전에 `checkpoints/temporal_cnn/submitted_best_backup.pth`로 원본을 자동 백업합니다. Git 저장소에서는 `git restore checkpoints/temporal_cnn/best.pth`로도 복원할 수 있습니다. 원래 실험의 수치와 PNG는 `results/`에 보존됩니다.

> **환경 안내:** 기본 `requirements.txt`는 **키포인트만으로 전체 과정을 실제 재현한 Python 3.13.5 / NumPy 2.3.5 / PyTorch 2.10.0+cpu / Matplotlib 3.10.8** 조합의 버전을 고정했습니다. 원 개발 PC의 `ai_class` 패키지 버전을 추정한 것은 아닙니다. GPU/OS에 따른 PyTorch 배포판과 재학습 결과는 달라질 수 있습니다.

## 1. 프로젝트 개요

인터넷에서 수집한 스쿼트, 런지, 힙 힌지 동작의 MediaPipe Pose 33개 3D 관절을 분석합니다. 원본 33관절 중 **양쪽 어깨·골반·무릎·발목·뒤꿈치·발끝의 12개 관절**을 선택하고, 위치 정규화·관절각·프레임 간 이동량을 조합하여 매 프레임 **83개 특징**을 만듭니다. 30프레임 시퀀스를 입력받는 **Temporal 1D CNN**으로 세 동작을 분류합니다. 팔꿈치와 손목은 사용하지 않지만, 상체 기울기를 계산하기 위해 어깨는 포함합니다.

- 분류 클래스: `hip_hinge=0`, `lunge=1`, `squat=2` (실제 코드 `src/config.py` 기준)
- 제공 데이터: **21개 NPZ** = 학습 15개(클래스당 5), 검증 3개(클래스당 1), 테스트 3개(클래스당 1)
- 슬라이딩 윈도우: **30프레임**, 이동 간격 **15프레임**
- 관절 특징: **12×3 위치 + 12×3 시간 차분 + 11개 각도·상대 위치 = 83개/프레임**
- CNN: Conv1D(83→64, k=5) → Conv1D(64→128, k=3) → Conv1D(128→128, k=3) → Mean/Max Pooling → Linear(256→64→3)
- 학습: Adam(lr=0.001, weight_decay=0.001), Cross Entropy, batch 16, epoch 30, seed 42
- 체크포인트: 검증 영상 Macro F1을 우선하고 동률이면 검증 윈도우 Macro F1로 선택

**이 프로젝트는 오직 최종 개선 모델 Temporal CNN만 학습/실행합니다.** 이전 Baseline MLP·Feature MLP 모델 코드는 포함하지 않았습니다.

## 2. Python 설치

Windows / PowerShell 예시입니다. **프로젝트 최상위 디렉터리**에서 터미널을 실행하세요.

```powershell
# Conda 사용 시 (기존 환경 ai_class 대신 새 환경 권장)
conda create -n lower_body_cnn python=3.13.5 -y
conda activate lower_body_cnn
python -m pip install -r requirements.txt
python --version
```

별도 Conda가 없으면 Python 3.13.5로 가상환경을 만들어 `python -m pip install -r requirements.txt`를 실행해도 됩니다. GPU가 필수는 아닙니다. PyTorch는 장치별 설치 경로가 다를 수 있으므로 GPU 사용 시 알맞은 PyTorch 배포판으로 설치하세요.

- `requirements.txt` = **NPZ로부터 학습·평가 재현에 필요한 고정 버전** (NumPy, PyTorch, Matplotlib)
- `requirements-dev.txt` = 선택적 자동 테스트 도구(Pytest, 검증된 버전)
- `requirements-video.txt` = **선택적** 영상에서 새 3D 관절을 추출할 때만 필요한 MediaPipe/OpenCV/Pytubefix (별도 호환 환경 필요 가능)

> 업로드된 ZIP의 컴파일 캐시에는 `cpython-39` 파일이 존재하지만, 이것은 현재 작성자의 실제 Python 버전을 증명하지 않습니다. 본 GitHub 재현 버전은 **Python 3.13.5에서 검증된 재현 설정**입니다.

## 3. 가장 쉬운 실행 (한 줄)

```powershell
python run_pipeline.py
```

위 명령은 다음 순서를 **자동으로** 실행합니다.

1. 제공된 21개 키포인트 NPZ와 Train/Val/Test 분할 검증
2. 학습/검증 `.npy`, 라벨/메타데이터 생성 (테스트 데이터는 학습 배열에 넣지 않음)
3. Temporal CNN **30 epoch** 학습 및 `best.pth`, `last.pth` 저장
4. 최적 체크포인트 기준 Validation 평가 및 혼동행렬
5. 독립 Test NPZ 평가 및 혼동행렬
6. `squat_test_01.npz`에 대한 단일 동작 추론

학습이 정상적으로 진행되는지만 간단히 확인하려면 `python run_pipeline.py --epochs 1`을 사용할 수 있지만, **이 경우 기존 30-epoch 실험 결과와 비교하면 안 됩니다.**

## 4. 단계별 수동 실행 (교수님 재현 점검용)

```powershell
# 0. 제공된 관절 21개 확인
python scripts/00_verify_keypoints.py

# 1. NPZ에서 학습·검증 데이터셋 생성 (Test 제외)
python scripts/02_create_dataset.py --seq-length 30 --stride 15

# 2. Temporal CNN 학습
python scripts/03_train.py --epochs 30 --batch-size 16 --seed 42

# 3. 검증 평가
python scripts/04_evaluate.py --split val

# 4. 처음 보는 테스트 NPZ에 대한 최종 평가
python scripts/04_evaluate.py --split test

# 5. 테스트 NPZ 하나에 대한 예측
python scripts/05_predict_video.py --input data/keypoints/squat_test_01.npz

# 6. 관절 전처리 시각화 (선택)
python scripts/07_visualize_keypoints.py --video-id squat_train_01
```

`01_extract_keypoints.py`는 **이미 21개의 NPZ가 있으므로 실행할 필요가 없습니다.** 새로운 MP4가 로컬에 있을 때만 `requirements-video.txt`를 추가 설치한 뒤 선택적으로 사용합니다. GitHub에는 MP4를 포함하지 않습니다.

## 5. 실행하면 새로 생성되는 산출물

| 단계 | 결과 경로 | 최초 ZIP 포함 여부 |
|:--|:--|:--|
| 0 | `data/keypoints/*.npz` **원본 21개** | **포함** |
| 1 | `data/dataset/X_train.npy`, `y_train.npy`, `X_val.npy`, `y_val.npy`, `meta_*.csv`, `labels.json`, `dataset_info.json` | 제외 (실행 시 생성) |
| 2 | `checkpoints/temporal_cnn/best.pth`, `last.pth` | **best.pth만 포함** (재학습 시 덮어씀) |
| 3·4 | `reports/temporal_cnn/*_metrics.json`, `*_confusion.png`, 예측 CSV | 제외 (평가 시 생성); 기존 증빙은 `results/`에 포함 |
| 5 | 터미널에 예측 동작 출력 | 출력만 수행 |

생성된 학습용 배열과 재실행 평가 파일은 **`.gitignore`로 제외**합니다. 단 **원본 최종 모델 `best.pth`와 원본 평가 증빙 `results/`는 GitHub에 포함**합니다. 지도 학습에 쓰이는 정답 동작 라벨은 미리 제공된 `data/manifest.csv`에 존재하고, `02_create_dataset.py`가 이를 이용해 `y_train.npy`, `y_val.npy`를 만듭니다.

### 원본 키포인트와 생성되는 데이터의 차이

- `data/keypoints/hip_hinge_train_01.npz` 등 21개: 사용자 원본 파일에 있던 **관절 좌표**. GitHub에 포함.
- `data/dataset/X_train.npy` 등: 관절을 30프레임 윈도우로 분리해 생성한 **모델 학습용 배열**. GitHub에서 제외.
- `checkpoints/temporal_cnn/best.pth`: **원본 ZIP에서 확인된 최종 제출 모델**. GitHub 포함. 재실행 시 덮어쓰므로 보존에 유의.
- `checkpoints/temporal_cnn/last.pth`: 재학습할 때 생성되는 마지막 Epoch 가중치. GitHub 제외.

## 6. 확인 가능한 출력 예시

원본 관절 21개를 이용해 `--seq-length 30 --stride 15`로 실행하면, 데이터 생성 단계는 다음과 같이 출력됩니다.

```text
train: X=(270, 30, 33, 3)  videos={'squat': 5, 'lunge': 5, 'hip_hinge': 5}
val:   X=(74, 30, 33, 3)   videos={'squat': 1, 'lunge': 1, 'hip_hinge': 1}
```

테스트 데이터는 학습 시퀀스에 포함되지 않으며, 최종 평가 시 별도로 **40개 구간**이 생성됩니다.

**원본 학습 결과 및 본 패키지 재현 검증**: Temporal CNN 검증 74/74(100%), 테스트 36/40(90%), 테스트 영상 3/3 정답. 앞서 키포인트만 남긴 별도 패키지에서 `python run_pipeline.py --epochs 30`을 실제 실행했을 때에도 **같은 결과가 생성되었습니다**. 최적 체크포인트는 별도로 포함되어 있지만, 이 재현 점검은 원본 체크포인트에 의존하지 않고 새로 학습시킨 결과입니다. 다른 운영체제와 패키지 버전에서도 **같은 숫자가 반드시 보장되는 것은 아닙니다**.

재현 점검에 사용한 별도 실행 환경: **Python 3.13.5 / NumPy 2.3.5 / PyTorch 2.10.0+cpu / Matplotlib 3.10.8**. 이는 원 개발자 PC 버전이 아닙니다. 이 제출판에서 기본 권장 환경은 재현 검증에 성공한 Python 3.13.5입니다. MediaPipe 기반 새 MP4 추출은 별도 호환 환경이 필요할 수 있습니다.

## 7. 데이터 독립성·재현성 한계

- 학습·검증·테스트 모두 **인터넷에서 수집한 동영상**을 바탕으로 생성한 관절 데이터입니다. 직접 촬영했다고 주장하지 않습니다.
- 원본 영상을 제출하지 않아 MP4 파일 해시를 다시 검사할 수 없습니다. `source_mapping.csv`에는 확인된 로컬 원본 파일명 매핑이 있고, 수행자/촬영 세션 ID는 미기입 상태입니다.
- 키포인트 파일 21개가 서로 다른 이름으로 구분되어 있지만, **실제 사람/세션 및 서로 다른 편집본의 원본 출처가 완전히 독립적이라고 입증되지는 않았습니다.** `00_verify_keypoints.py`와 `manifest.py`는 알려진 중복 정보 및 NPZ 해시를 검사하고 미확인 사항은 경고합니다.
- 검증 영상 3개·테스트 영상 3개에서 파생된 윈도우는 겹치므로 74개·40개의 샘플을 서로 독립적인 영상으로 해석하면 안 됩니다.
- 교수님 최종 가이드는 테스트 영상의 직접 촬영을 원칙으로 합니다. 인터넷 영상으로 대체한 **실제 사유**는 보고서에 별도로 정확히 기재해야 합니다.

## 8. 프로젝트 구성

```text
Lower_Body_Temporal_CNN_Reproducible/
├── README.md                   # 현재 문서
├── requirements.txt           # 키포인트부터 재현 가능한 최소 의존성
├── requirements-video.txt     # 새 MP4용 선택적 라이브러리
├── requirements-dev.txt       # 자동 테스트용
├── .python-version            # 재현 검증 Python 3.13.5
├── .gitignore                 # 영상/학습결과 업로드 방지
├── run_pipeline.py            # 전체 자동 실행
├── scripts/
│   ├── 00_verify_keypoints.py # NPZ 데이터 검증
│   ├── 01_extract_keypoints.py# 선택: 새 MP4 → NPZ
│   ├── 02_create_dataset.py   # Train/Val 윈도우 데이터셋 생성
│   ├── 03_train.py            # Temporal CNN 학습
│   ├── 04_evaluate.py         # Val/Test 혼동행렬 및 성능
│   ├── 05_predict_video.py    # NPZ/MP4 단일 동작 예측
│   └── 07_visualize_keypoints.py
├── src/                        # 특징 추출 / 모델 / 체크포인트 등
├── data/
│   ├── manifest.csv           # 원본 21개의 라벨/분할 정보
│   ├── source_mapping.csv     # 원본 파일명 매핑
│   ├── keypoints/             # **21개 NPZ 포함**
│   └── dataset/               # 비어 있음. 실행 시 생성
├── checkpoints/temporal_cnn/  # best.pth 포함. 재학습 시 새 best/last 생성
├── reports/temporal_cnn/      # 비어 있음. 재실행 평가 시 생성
├── results/                   # 원본 모델 비교·검증/테스트 혼동행렬·학습곡선
└── tests/                     # 재현성 검사
```

## 9. 자동 테스트 / GitHub 업로드

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

업로드할 때는 GitHub에서 빈 저장소를 만들고(초기 README 자동 생성 선택 안 함), 프로젝트 루트에서 다음을 실행합니다.

```powershell
git init
git branch -M main
git add .
git status
git commit -m "Temporal CNN reproducible project with final checkpoint and evaluation evidence"
git remote add origin https://github.com/USERNAME/lower-body-temporal-cnn.git
git push -u origin main
```

`USERNAME`을 계정 ID로 변경합니다. 제출 시 **Public**으로 전환합니다. MP4 또는 생성된 `.npy`/`last.pth`가 `git status`에 나타나면 커밋 전에 `.gitignore`를 다시 점검하세요. 새로 재학습하면 버전 관리 중인 `best.pth`가 변경될 수 있습니다. 제출한 기존 모델을 유지하려면 `git restore checkpoints/temporal_cnn/best.pth`를 실행하세요. `best.pth`와 `results/*.png`는 의도적으로 업로드합니다.


## 10. 제출된 최적 모델 및 원본 성능 증빙

`checkpoints/temporal_cnn/best.pth`는 **처음 업로드한 `lower_body_action_ml(1).zip`에서 꺼낸 원본 파일**입니다. 체크포인트 메타데이터: `model_name=temporal_cnn`, 입력 `30×83`, 3개 클래스, **best epoch 2**, seed 42. 이 파일은 원본 ZIP의 가중치와 동일합니다.

**원본 실험 검증 결과** (`results/val_model_comparison.csv`):

| 모델 | Val 윈도우 정확도 | Val Macro F1 | Best Epoch |
|---|---:|---:|---:|
| Baseline MLP | 78.38% | 0.7685 | 11 |
| Feature MLP | 98.65% | 0.9787 | 12 |
| Temporal CNN | 100.00% | 1.0000 | 2 |

최종 CNN 테스트: 윈도우 **36/40 = 90.0%**, Macro F1 **0.8655**, 영상 **3/3 정답**. 검증·테스트는 별도 영상 3개씩에서 추출한 겹치는 윈도우들이므로 독립 영상 수는 적습니다.

`results/`에는 다음 파일이 포함됩니다.

- `val_model_comparison.png`: 세 모델의 검증 성능 비교 그래프
- `baseline_val_window_confusion.png`, `feature_mlp_val_window_confusion.png`, `temporal_cnn_val_window_confusion.png`: 모델별 검증 혼동행렬
- `temporal_cnn_test_window_confusion.png`: **최종 CNN의 테스트 혼동행렬** (스쿼트↔힙 힌지 오분류 4개)
- `temporal_cnn_test_video_confusion.png`: 영상 단위 테스트 혼동행렬
- `temporal_cnn_accuracy_curve.png`, `temporal_cnn_loss_curve.png`: 원본 `history.csv`에서 생성한 학습 곡선
- `*_metrics.json`, `temporal_cnn_test_window_predictions.csv`: 원본 수치 및 오분류 검토 근거

> **재현 절차의 차이**: 원본 `best.pth`로 결과만 확인하려면 데이터 생성 후 `python scripts/04_evaluate.py --split val`와 `--split test`를 실행하세요. CNN을 **처음부터** 재학습하려면 `python run_pipeline.py`를 실행하세요. 이 명령은 제공한 사전학습 모델을 다시 학습에 활용하지 않고 모델을 새로 초기화해 학습합니다. 다만 기존 `best.pth`를 덮어쓰지만 실행 스크립트가 원본 사본을 `submitted_best_backup.pth`로 생성합니다.

> **데이터와 출처**: 21개 동작 영상은 모두 인터넷 수집 자료이며 GitHub에는 영상 대신 키포인트 NPZ만 저장합니다. 테스트 수행자·촬영 세션의 독립성은 완전히 확인되지 않았습니다. 원본 영상 식별 정보가 부족한 부분을 임의로 채우지 않았습니다.
