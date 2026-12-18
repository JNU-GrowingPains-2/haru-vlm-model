# 하루동화 캐릭터 생성 방법 ①: VLM 외형 분석 기반 생성 (예비 실험)

아이 사진 1장을 **VLM(Qwen3-VL-8B)이 읽어 외형 라벨**을 뽑고, 그 라벨을 정해진 문장 틀에 채운 **설명문만으로** 그림 AI(gpt-image-1.5)가 동화 캐릭터를 그리는 방식을 검증한 코드다.

이 레포에는 **코드와 설정만** 있다. 아이 사진, 사람 정답 라벨, VLM 출력, 생성 그림은 넣지 않는다 (AI-Hub 데이터 이용 정책).

작성: 임혜원 (예비 실험, 라벨 15개 · 평가 107명). 본 파이프라인(라벨 37개, 147명)은 별도 코드다.

## 구성

| 부분 | 역할 | 파일 |
|---|---|---|
| Qwen3-VL-8B-Instruct | 사진을 보고 외형 라벨을 고름 (최종 채택) | `pipeline/run_vlm.py` |
| InternVL3.5-8B, LLaVA-OneVision-7B | 비교용 VLM | `pipeline/run_vlm.py` |
| 라벨 정의 | 라벨 15개 항목, 보기, 판단 기준 | `config/codebook.json` |
| VLM 질문 | P0~P3 중 P2 고정 ("보이지 않으면 unknown") | `config/prompts.json`, `config/FROZEN.json` |
| 문장 틀 | 라벨 값 → 정해진 영어 문구 → 설명문 (AI 없음) | `pipeline/build_image_prompts.py` |
| gpt-image-1.5 | 설명문만 보고 캐릭터를 그림 (사진은 보내지 않음) | `pipeline/generate_images_openai.py` |
| 그림체 | 하루동화 화풍 문장 | `config/styles/haru.txt` |

## 흐름

```
아이 사진
  → Qwen3-VL-8B (RunPod GPU)   보기 중 하나 선택: 앞머리 none/partial/full, 안경 none/present ...
  → 문장 틀 (코드)              "full straight bangs covering the forehead; wearing glasses"
  → 설명문                      + 나이·성별(입력값) + 고정 문장(구도·옷·배경) + 그림체
  → gpt-image-1.5 (OpenAI API)  1024x1024, quality medium
  → 캐릭터 PNG
```

## 설치

- VLM 단계: NVIDIA GPU 24GB (검증: RunPod RTX 4090, torch 2.8.0 + CUDA 12.9, transformers 5.24.1)
- 나머지 단계: GPU 없는 PC (검증: Windows 11, Python 3.13)

```bash
pip install -r requirements.txt
```

OpenAI API 키는 코드에 적지 않고 환경 변수로 넣는다.

```powershell
$env:OPENAI_API_KEY = "..."
```

## 사용

레포 루트에서 실행한다.

```bash
python pipeline/build_prompts.py                                    # VLM 질문 P0~P3 → config/prompts.json
python pipeline/run_vlm.py --stage dev                              # [GPU] 개발 80장 × P0~P3 × VLM 3종
python pipeline/score_vlm.py --stage dev                            # 사람 정답과 비교해 질문 선택
python pipeline/run_vlm.py --stage eval --prompt P2                 # [GPU] 평가 107장, 질문 P2 고정
python pipeline/score_eval.py                                       # VLM 3종 채점, 최종 VLM 선택
python pipeline/build_image_prompts.py --stage eval --variants face # 라벨 → 설명문
python pipeline/generate_images_openai.py --prompts image_prompts_eval.json --dry-run
```

- `pipeline/run_vlm.py`는 끊겨도 다시 실행하면 이어서 한다. 모델은 Pod 디스크(`/root/hf_cache`)에 받고 다 쓰면 지운다.
- `pipeline/generate_images_openai.py`는 생성 전에 장수와 요금 안내를 보여 주고 확인을 받는다. `--dry-run`은 목록만 보여 준다.

## 걸리는 시간

| 단계 | 환경 | 장당 중앙값 (p50) |
|---|---|---|
| VLM 라벨 추출 (Qwen3-VL-8B, 질문 P2) | RunPod RTX 4090 | 약 4.6초 (p95 4.8초) |
| 그림 생성 (gpt-image-1.5, medium) | OpenAI API | 약 10.7초 |

## 설정

| 항목 | 값 |
|---|---|
| VLM 생성 | 샘플링 끔(greedy), batch 1 |
| VLM 질문 | P2 (`config/FROZEN.json`에 해시 기록) |
| 이미지 모델 | gpt-image-1.5, 1024x1024, quality medium |
| 고정 문장 | 정면 상반신, 하늘색 라운드 티셔츠, 크림색 배경, 글자 없음 |
| 나이·성별 | VLM이 판단하지 않고 입력값 사용 (서비스에서는 부모 입력) |

## 결과 요약

| VLM | 머리·소품 7개 항목 macro-F1 |
|---|---|
| **Qwen3-VL-8B** | **0.80** (채택) |
| InternVL3.5-8B | 0.62 |
| LLaVA-OneVision-7B | 0.56 |

- 라벨 후보 15개 중 합격선(보임 비율, 다시 달기 일치, 쏠림, 같은 아이 두 사진 일치)을 넘은 것은 머리·소품 7개뿐이었다.
- 얼굴형·눈·코·입 같은 얼굴 세부는 같은 아이 두 사진에서도 답이 흔들렸고, 얼굴 비율 13개를 직접 재도(MediaPipe) 같은 아이 일치도(ICC)가 모두 0.5 미만이었다.
- 그래서 얼굴 세부 대신 글로 안정적으로 전달되는 머리 모양·안경·소품과 그림체에 집중했다.

## 폴더

```
├── pipeline/    방법 ① 본 흐름 (12개)
│     select_photos · select_eval40         사진 고르기
│     label_tool · analyze_labels           사람 정답 라벨 도구, 라벨 검증(R1~R4)
│     build_prompts · run_vlm               VLM 질문 만들기, 라벨 추출 [GPU]
│     score_vlm · score_eval*               VLM 채점
│     build_image_prompts                   라벨 → 설명문
│     generate_images_openai · make_boards  그림 생성, 비교판
├── analysis/    얼굴 세부가 왜 글로 안 전달되는지 원인 분석 (6개)
│     measure_faces                         얼굴 비율 직접 측정 (MediaPipe)
│     run_vlm_scores · score_vlm_scores     보기별 확률 점수 [GPU]
│     build_r5_prompts · run_r5b            특징 하나만 바꿔 그리기
│     run_4cut                              네 컷 만화에서 같은 아이로 보이는지
├── config/      라벨 정의, VLM 질문, 그림체 문장, 사진 목록 열 예시
├── requirements.txt
└── README.md
```

모든 스크립트는 레포 루트를 기준으로 `config/`와 데이터 폴더(`photos/`, `manifest/`, `labels/`, `out/`: 업로드하지 않음)를 찾는다.

## 주의

- 아이 사진은 RunPod 서버 안에서만 읽고, 밖으로 나가는 것은 텍스트 라벨뿐이다. 그림 AI에는 사진을 보내지 않는다.
- 이 레포에 아이 사진, 사진 목록, 라벨, VLM 출력, 생성 그림을 올리지 않는다. 재현하려면 AI-Hub 데이터를 직접 받아 `photos/`, `manifest/`, `labels/`, `out/`을 만든다.
- `pipeline/select_photos.py`는 AI-Hub 원본 zip(`team1_stage2.zip`)이 레포 바깥 상위 폴더에 있어야 동작한다.
- `analysis/measure_faces.py`는 MediaPipe `face_landmarker.task`를 `models/`에 두어야 한다.

## 공개 모델 라이선스

- Qwen3-VL-8B-Instruct: Apache-2.0
- InternVL3.5-8B (`OpenGVLab/InternVL3_5-8B-HF`): Apache-2.0
- LLaVA-OneVision-7B (`llava-hf/llava-onevision-qwen2-7b-ov-hf`): Apache-2.0
- MediaPipe Face Landmarker: Apache-2.0
- gpt-image-1.5: OpenAI API 이용 약관
