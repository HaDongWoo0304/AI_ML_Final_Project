# GitHub 제출 직전 점검

- [ ] `.gitignore` 확인: `.mp4`, 생성 `.npy`, 가상환경, 개인정보 파일 제외
- [ ] `data/keypoints/` 안에 NPZ 21개 있는지 확인
- [ ] `checkpoints/temporal_cnn/best.pth` 포함 확인 (원본 학습 모델)
- [ ] `results/`의 혼동행렬과 결과 그래프를 GitHub 웹에서 열 수 있는지 확인
- [ ] `README.md`와 `requirements.txt`가 루트에 있는지 확인
- [ ] 새 환경에서 `pip install -r requirements.txt` 후 `python run_pipeline.py` 실행
- [ ] 재실행된 `reports/temporal_cnn/`에 결과가 생성되는지 확인
- [ ] 재학습 전 `submitted_best_backup.pth` 자동 생성 확인. 재학습 후 원본을 유지하려면 `git restore checkpoints/temporal_cnn/best.pth` 실행
- [ ] GitHub 저장소 Public 설정
- [ ] 별도의 1~3분 MP4 데모를 E-class로 제출 (GitHub에는 포함하지 않음)
- [ ] 기술 보고서 PDF를 E-class로 제출

실험용 MLP 실행 코드는 제외했지만 이전 실험의 정확도·혼동행렬은 `results/`로 제공됩니다.
