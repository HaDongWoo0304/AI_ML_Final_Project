# 최종 프로젝트 결과 증빙 (원본 실험 기반)

이 폴더는 `lower_body_action_ml(1).zip`의 `reports/`에서 **그대로 가져온 결과 및 예측 파일**과, 동일한 원본 학습 이력 CSV를 읽어 새로 그린 두 개의 학습 곡선을 포함합니다. 코드의 재실행으로 생성되는 `reports/`와 구분하기 위해 `results/`에 원본을 보존했습니다.

- `val_model_comparison.png` — Baseline MLP / Feature MLP / Temporal CNN 검증 비교.
- `*_val_window_confusion.png` — 원본 검증 구간별 혼동행렬.
- `temporal_cnn_test_window_confusion.png` — 최종 테스트 구간별 혼동행렬.
- `temporal_cnn_test_video_confusion.png` — 최종 테스트 영상별 혼동행렬.
- `temporal_cnn_accuracy_curve.png`, `temporal_cnn_loss_curve.png` — 원본 `temporal_cnn_training_history.csv`에서 다시 시각화.

정확도는 CNN 검증 74/74=100%, 테스트 36/40=90%, 테스트 영상 3/3=100%입니다. 테스트 영상은 서로 다른 split에 배치되었지만 수행자·촬영세션 독립성이 충분히 입증되지 않았음을 원본 메트릭의 경고에서 확인할 수 있습니다.
