# Wafer Defect Classification API

## 0. 백엔드 아키텍처

![Backend Architecture](images/backend_architecture.png)
> *추후 아키텍처 다이어그램 이미지를 `images/backend_architecture.png` 경로에 추가할 예정입니다.*

---

## 1. 개요

이 프로젝트는 반도체 웨이퍼의 결함을 자동으로 분류하는 딥러닝 모델을 기반으로 한 REST API 서버입니다.

주요 기능은 다음과 같습니다.
- **CNN 모델 학습**: `LSWMD.pkl` 데이터셋을 사용하여 웨이퍼 결함(Center, Donut, Edge-Loc 등)을 분류하는 CNN 모델을 학습합니다.
- **API 제공**: 학습된 모델을 사용하여, 이미지 형식의 웨이퍼 맵 데이터를 입력받아 결함 유형을 예측하는 `/predict` API 엔드포인트를 제공합니다.
- **Docker 기반 배포**: FastAPI로 구현된 애플리케이션을 Docker 컨테이너화하여 AWS ECS 등 다양한 환경에 쉽게 배포할 수 있도록 구성했습니다.

---

## 2. 모델 학습 과정

모델 학습은 `training/train.py` 스크립트를 통해 실행되며, 전체 과정은 `src` 디렉토리의 모듈들을 활용하여 구성됩니다.

### `src` 디렉토리 구조 및 역할

```
src/
├── __init__.py
├── config.py           # 데이터 경로, 모델 저장 경로, 하이퍼파라미터 등 주요 설정 관리
├── data_loader.py      # 데이터 로딩, 전처리(리사이징, 클래스 밸런싱), DataLoader 생성
├── earlystopping.py    # 과적합 방지를 위한 Early Stopping 로직 구현
├── model.py            # PyTorch 기반의 CNN 모델 아키텍처 정의
├── predictor.py        # 학습된 모델을 로드하여 예측을 수행하는 클래스
└── visualization.py    # 학습 과정 및 결과(Loss, Accuracy, ROC Curve) 시각화
```

### 학습 단계

1.  **데이터 로딩 및 전처리 (`data_loader.py`)**:
    - `LSWMD.pkl` 데이터를 `pandas.DataFrame`으로 로드합니다.
    - 불필요한 데이터를 제거하고 레이블을 인코딩합니다.
    - 모든 웨이퍼 맵 이미지의 크기를 동일하게 조정합니다.
    - 클래스 불균형 문제를 해결하기 위해 각 결함 유형별 데이터 수를 리샘플링하여 균형을 맞춥니다.
    - 전처리된 데이터를 PyTorch `DataLoader` 형식으로 변환합니다.

2.  **모델 학습 (`train.py`)**:
    - `src/model.py`에 정의된 `CNN` 모델을 초기화합니다.
    - `AdamW` 옵티마이저와 `CrossEntropyLoss` 손실 함수를 사용하여 모델을 학습합니다.
    - 검증 데이터셋의 F1-score를 기준으로 `EarlyStopping`을 적용하여 최적의 성능을 내는 모델을 저장하고 과적합을 방지합니다.

3.  **결과 저장**:
    - 학습이 완료되면 가장 성능이 좋았던 모델(`wafer_cnn_model_best.pth`)과 학습 과정 로그를 `saved_models/` 디렉토리에 저장합니다.
    - 학습 손실 및 정확도, ROC Curve 그래프를 아래와 같이 시각화하여 저장합니다.

### 학습 결과

![Training Log](saved_models/training_log.png)
*<p align="center">Epoch에 따른 학습 및 검증 손실/정확도</p>*

![ROC Curve](saved_models/roc_curve.png)
*<p align="center">각 결함 유형에 대한 ROC Curve</p>*

---

## 3. 모델 사용 및 API 설명

학습된 모델은 `app/main.py`의 FastAPI 애플리케이션을 통해 서비스됩니다. 이 애플리케이션은 Docker 컨테이너로 실행됩니다.

### 실행 과정

1.  **Docker 이미지 빌드**: `Dockerfile`은 Python 3.9 환경을 기반으로 필요한 라이브러리를 설치하고 소스 코드를 컨테이너에 복사합니다.
2.  **애플리케이션 실행**: 컨테이너가 실행되면 Uvicorn 서버가 `app/main.py`의 FastAPI 앱을 실행합니다.
3.  **모델 로딩**: 서버가 시작될 때, AWS S3 버킷에서 미리 학습된 모델 파일(`model.pth`)을 메모리로 직접 로드하여 초기화합니다. 이를 통해 API 요청 시 빠른 예측이 가능합니다.

### API 엔드포인트: `/predict`

-   **Method**: `POST`
-   **Description**: 2D 배열 형태의 웨이퍼 맵 데이터를 받아 어떤 유형의 결함인지 예측합니다.
-   **Request Body**:
    ```json
    {
      "waferMap": [
        [0.0, 0.0, 1.0, ...],
        [0.0, 0.0, 1.0, ...],
        ...
      ]
    }
    ```
-   **Success Response (200)**:
    ```json
    {
      "predicted_class": "Edge-Loc"
    }
    ```
-   **Error Response (500)**:
    ```json
    {
      "error": "Error message details..."
    }
    ```

---

## 4. 결론 및 활용 방안

이 프로젝트는 반도체 제조 공정에서 발생하는 웨이퍼 결함을 신속하게 식별하기 위한 자동화된 시스템입니다.

FastAPI를 통해 제공되는 REST API는 다른 시스템(예: 생산 관리 시스템, 데이터 분석 대시보드)과 쉽게 연동할 수 있습니다. Docker와 AWS S3를 활용한 배포 아키텍처는 안정적이고 확장성 있는 서비스를 가능하게 하므로, 실제 산업 현장에서 품질 관리(QC) 프로세스를 개선하고 수율을 높이는 데 기여할 수 있습니다.
