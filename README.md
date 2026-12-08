# ROMOMO: 좁은 골목 ROMO-B 속도 생성과 광고 콘텐츠 전환

홍익대 UROP (HI-RACE) ROMO-B 프로젝트 중 **속도 생성** 담당 부분(정윤선).
Valeo SCALA Gen2 LiDAR와 RealSense D435(depth만)로 전방 물체를 칼만 추적하고, MPC로 안전한 전진 속도를 만든다.
같은 추적 결과로 정차 중 화면 앞 보행자의 관심(머문 시간·감속)을 판단해 광고 콘텐츠를 바꾸는 FSM도 들어 있다.

## 구성

```
LiDAR ─ lidar_bridge(C++) ─┐
                           ├─ 2D 칼만 추적 (track2d) ─ 융합 ─ MPC 속도 / 안전 정지 / 대피 속도 (rt_fusion)
D435 depth ─ 덩어리 추출 ──┘                        └─ 관심 판단 (interest) ─ 콘텐츠 FSM 3비트 코드 (content_fsm)
```

| 파일 | 내용 |
|---|---|
| `rt_fusion.py`, `rt_config.json` | 실차 속도 생성 핵심: 측정 → 추적 → 융합 → MPC/비상 정지 → 로그 |
| `track2d.py` | 2D 등속 칼만 추적(위치·지면 속도), 자차 이동·회전 보정, 시야 밖(근접·시야각·가림) 예측 |
| `interest.py` | 하반신 움직임만으로 관심 판단: 머문 시간, 감속, 접근 |
| `content_fsm.py` | 콘텐츠 전환 FSM, 상태를 3비트 코드로 출력(UDP 선택) |
| `content_player.py`, `content/` | 표시 프로그램: UDP 코드를 받아 LED 콘텐츠 영상(`content/Windows_MP4`)을 반복 재생 |
| `rt_live.py`, `rt_replay.py`, `rt_report.py` | 실차 실행, 녹화 세션 재생, 로그 → 검증 값 |
| `refuge_speed.py`, `route_*.py`, `paper_eval.py` | 접근 차량 조우 시 대피 공간까지의 속도 결정과 골목 경로 분석 |
| `sim.py`, `sim_live.py`, `mission_demo.py` | 1차원 골목 시뮬레이터(TTC/MPC 비교, 센서 고장), 슬라이더 창, 미션 데모 |
| `kalman.py`, `ttc.py`, `speed_controller.py`, `fusion_clearance.py`, `track_fusion.py` | 초기 1D 구성요소와 실제 로그 퓨전 비교 |
| `ground.py`, `frames.py`, `make_ego.py`, `depth_*.py` | 지면 평면, 좌표 변환, 로봇 속도, depth 처리 |
| `cpp/` | LiDAR 중계기(`lidar_bridge`)와 C++ 재생 코드 (SDK 필요) |
| `matlab/` | 시뮬레이터 MATLAB 이식 (MPC, TTC) |
| `test_*.py` | 합성 측정 시험 |
| `paper/` | 수식·파이프라인 문서, 실험 안내, 논문 초안 |
| `report/` | 2026-12 ROMO-B 팀 보고서 v2와 개인 보고서 `20261208_..._칼만추적_속도생성_보고서` (LaTeX 원본, PDF, 그림). 빌드: `xelatex` 두 번 (UROP 폴더 기준 `docs/reports/` 경로) |
| `sim_out3/`, `mission_out/`, `route_out/`, `track_out/`, `fusion_cmp/`, `refuge_out/` | 결과 요약 |

## 핵심 수식

추적 예측(로봇 좌표, 상태 `[x, y, vx, vy]`, 지면 기준 속도):

```
p' = R(-ω·dt) · (p + v·dt − [v_ego·dt, 0])
v' = R(-ω·dt) · v
```

MPC는 4 s 앞(0.2 s × 20단계)을 예측해, 간격 `g_k = d + v_o·k·h − s_k − v(τ_lat+τ) − (d_safe + m + 2σ_d)`가 음수가 되지 않는 가속도 후보 중 비용이 가장 작은 것을 고른다.
자세한 식은 `paper/pipeline_and_formulas.md`에 있다.

## 콘텐츠 FSM 상태 코드

| 코드 | 상태 | 조건 |
|---|---|---|
| 000 | BOOT | 켜짐 직후 |
| 001 | IDLE | 기본 광고 |
| 010 | ATTRACT | 화면 앞에서 감속·접근·멈춤 |
| 011 | ENGAGE | 관심(머문 시간 ≥ 2 s, 또는 감속 뒤 ≥ 1 s) |
| 100 | OUTRO | 관심 보인 사람이 떠남 |
| 101 | DRIVE | 전진/후진 중(제자리 회전 제외) |
| 110 | ALERT | 비상 정지, 센서·속도 끊김 (즉시) |

## 실행

```
pip install -r requirements.txt matplotlib
python test_track2d.py          # 2D 추적·시야 밖 예측 시험
python test_rt_fusion.py        # 속도 생성 폐루프·안전 동작 시험
python test_content.py          # 관심 판단·콘텐츠 FSM 시험
python test_content_player.py   # 콘텐츠 파일 선택·UDP 수신 시험
python content_player.py --demo 3   # 화면만 확인 (상태 7개를 3 s 씩)
python content_player.py --fullscreen   # FSM 코드(127.0.0.1:47010) 받아 표시
python sim.py demo oncoming ctrl=mpc sensor=fused out.png
python rt_replay.py <세션 폴더>   # 녹화 세션을 실차 코드로 재생
```

실차: `cpp\build.bat`로 `lidar_bridge.exe`를 빌드해 실행한 뒤 `python rt_live.py` (자세한 인자는 각 파일 머리말).

## 결과 요약

- 시뮬레이션(시나리오 6종): MPC는 TTC 규칙보다 안전거리 위반 0.43 → 0, jerk RMS 4.0 → 2.3 m/s³.
  한 센서 고장 시 단일 센서는 83% 충돌했고, LiDAR–depth 융합은 충돌 0이었다.
- 실차(2026-12-06, 4회 1,370 s): 속도 생성은 속도 상한에 쓰지 않고 병행 실행·기록. LiDAR 25 Hz / depth 6.5–9.7 Hz, 제어 주기 계산 중앙값 1.0 ms.
- 12/06 측정 4회 재생: 2D 추적과 1D 추적의 정지 시간이 비슷했다(135.2 s / 131.0 s).
- 속도 생성을 속도 상한으로 쓴 실차 주행, 2D 추적 폐루프 실차 시험, 콘텐츠 FSM·표시 프로그램 실차 시험은 아직 하지 않았다.

## 포함하지 않은 것

- Valeo SCALA SDK: 라이선스 때문에 직접 받아 `Valeo_Scala_C++_SDK/`에 둔다.
- 원본 센서 로그, `lidar_poses.csv`: 크기와 위치 정보 때문에 제외했다.
- 팀원 코드(`teleop/`, 통합 제어기)와 공동 논문 원문.
