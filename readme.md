# FER_Model(cha)

소개팅/화상 통화 서비스용 실시간 얼굴 표정 인식(FER) 모델을 만들기 위한 기획, 설계, 스켈레톤 코드입니다.

이 프로젝트의 목표는 연구용 최고 정확도 모델이 아니라, 프론트엔드 WebRTC/MediaPipe 파이프라인과 잘 붙는 경량 FER 모델을 빠르게 만들고 ONNX로 배포하는 것입니다.

## 핵심 방향

1. 실시간성 우선
   - VGG19 같은 무거운 모델은 배제합니다.
   - MobileNetV3-small 또는 ShuffleNetV2 계열을 기본 후보로 둡니다.
   - 48x48 또는 64x64 입력을 사용해 브라우저/모바일 추론 비용을 낮춥니다.

2. 학습/추론 전처리 일치
   - 프론트엔드가 MediaPipe로 얼굴을 검출한다면 학습 데이터도 같은 기준으로 얼굴을 crop해야 합니다.
   - 단순 bounding box crop보다, 양쪽 눈 landmark를 이용해 face alignment 후 crop하는 방식을 권장합니다.

3. 소개팅 서비스에 맞는 감정 클래스
   - 7-class FER를 그대로 쓰지 않고 서비스 UX에 맞게 4~5개 클래스로 줄입니다.
   - 추천 클래스:

```text
positive  = happy
neutral   = neutral
surprise  = surprise
negative  = angry + sad + disgust + fear
unknown   = low confidence 또는 얼굴 품질 낮음
```

4. Neutral 보수화
   - 화상 통화에서는 대부분의 시간이 neutral입니다.
   - negative 오탐은 UX 리스크가 크므로, neutral oversampling, class weight, threshold 정책을 함께 사용합니다.

5. 안정적인 UI 출력
   - 모델 raw prediction을 그대로 UI에 표시하지 않습니다.
   - 확률값은 EMA로 smoothing합니다.
   - 하트/이펙트 같은 UI trigger는 majority vote 조건으로 분리합니다.

6. ONNX 배포
   - PyTorch 학습 완료 후 ONNX로 변환합니다.
   - ONNX Runtime에서 PyTorch 출력과 비교합니다.
   - FP32 baseline 측정 후 FP16/INT8 quantization을 비교합니다.

## 권장 개발 순서

```text
1. 감정 클래스 정의
2. MediaPipe landmark 기반 align + crop 규격 확정
3. 데이터셋 라벨 remapping
4. DataLoader smoke test
5. MobileNetV3-small baseline 학습
6. validation accuracy/confusion matrix 확인
7. checkpoint 저장
8. ONNX export
9. ONNX Runtime 교차 검증
10. 프론트엔드 latency/FPS/메모리 테스트
11. smoothing + trigger 정책 조정
```

## 현재 Kaggle 이미지 데이터 사용 방법

현재 Kaggle FER 이미지 폴더 구조는 원본으로 유지합니다.

```text
data/images/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/
```

학습에는 원본 이미지를 바로 쓰지 않고, `prepare_dataset.py`로 전처리한 결과를 사용합니다.

```text
data/processed_images/
├── train/
│   ├── positive/
│   ├── neutral/
│   ├── surprise/
│   └── negative/
└── val/
    ├── positive/
    ├── neutral/
    ├── surprise/
    └── negative/
```

CSV는 `relative_path,label` 형식입니다.

```csv
relative_path,label
train/positive/Training_0001.jpg,positive
train/negative/Training_0002.jpg,negative
val/neutral/PrivateTest_0001.jpg,neutral
```

전처리 실행:

```bash
python scripts/prepare_dataset.py --config configs/default.yaml
```

학습 실행:

```bash
python scripts/train.py --config configs/default.yaml
```

ONNX 변환:

```bash
python scripts/export_onnx.py --config configs/default.yaml
python scripts/validate_onnx.py --config configs/default.yaml
```

## 디렉토리 구조

```text
FER_Model(cha)/
├── readme.md
├── requirements.txt
├── configs/
│   └── default.yaml
├── src/
│   └── fer_model/
│       ├── __init__.py
│       ├── config.py
│       ├── labels.py
│       ├── preprocessing.py
│       ├── dataset.py
│       ├── model.py
│       ├── smoothing.py
│       └── metrics.py
└── scripts/
    ├── prepare_dataset.py
    ├── train.py
    ├── export_onnx.py
    ├── validate_onnx.py
    └── realtime_policy_demo.py
```

## 입력 명세 초안

프론트엔드와 반드시 맞춰야 하는 계약입니다.

```text
face detector: MediaPipe Face Detection 또는 Face Mesh
alignment: 양쪽 눈 중심을 기준으로 roll angle 보정
crop padding: face box 기준 15~25%
input size: 64x64 권장, ultra-low latency면 48x48
color: RGB 권장
value range: float32, 0.0 ~ 1.0
tensor shape: [1, 3, H, W]
normalization: mean/std 사용 시 프론트엔드와 동일하게 적용
output: class logits 또는 softmax probabilities
class order: configs/default.yaml의 class_names 순서
```

## Face Alignment 개념

MediaPipe landmark에서 왼쪽 눈 중심과 오른쪽 눈 중심을 얻습니다.

```text
angle = atan2(right_eye_y - left_eye_y, right_eye_x - left_eye_x)
```

이 angle이 0도가 되도록 이미지를 얼굴 중심 기준으로 회전한 뒤 crop합니다. 프론트엔드와 학습 데이터 생성 코드가 같은 수식과 padding을 써야 실제 성능이 안정됩니다.

## Neutral / Negative 정책

서비스에서는 negative 오탐을 특히 보수적으로 다루는 것이 좋습니다.

추천 정책:

```text
neutral은 학습 데이터 비중을 충분히 확보한다.
negative는 angry/sad/disgust/fear를 하나로 묶되, 추론 threshold를 높인다.
confidence가 낮거나 얼굴 품질이 낮으면 unknown으로 보낸다.
UI에는 negative를 직접 노출하지 않고 내부 engagement signal로만 사용한다.
```

## Smoothing / Trigger 정책

모델 출력 안정화와 UI 이벤트 발생 조건은 분리합니다.

```text
EMA: 매 프레임 확률값 안정화
Majority Vote: 최근 N프레임 중 특정 클래스가 M회 이상일 때 UI trigger
```

예시:

```text
최근 15프레임 중 positive가 10프레임 이상
그리고 평균 confidence가 0.7 이상
이면 하트 이펙트 trigger
```

## ONNX / Quantization 전략

처음부터 quantization을 전제로 복잡하게 가지 말고, 순서대로 비교합니다.

```text
1. PyTorch FP32 checkpoint
2. ONNX FP32 export
3. ONNX Runtime 결과 비교
4. FP16 변환 테스트
5. INT8 quantization 테스트
6. 정확도, latency, 모델 크기 비교
```

브라우저에서는 backend(WebAssembly, SIMD, WebGL, WebGPU)에 따라 FP16/INT8의 체감 속도가 달라질 수 있습니다. 반드시 실제 타깃 환경에서 측정해야 합니다.

## 현재 상태

이 폴더는 바로 완성 학습을 수행하는 코드가 아니라, 모델 개발 사이클을 빠르게 시작하기 위한 스켈레톤입니다. 각 script에는 TODO가 남아 있으며, 실제 데이터 경로와 클래스 정책을 확정한 뒤 채워 넣으면 됩니다.
