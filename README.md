# 좁은 골목 주행용 속도 생성 센서 퓨전 (ROMO-B)

라이다(Valeo SCALA Gen2)와 깊이 카메라(RealSense D435, depth만)의 전방 거리를 장애물별 칼만 트랙으로 합치고,
TTC와 MPC로 속도를 만든다. 시뮬레이터, 로그 처리 코드, 논문 초안이 들어 있다.

> 시뮬레이션 결과는 모두 **가정값**(로봇 지연, 감속 한계, 종류별 정책 값) 기준이다. 장애물 단위 퓨전은 아직 실제 로그에 적용하지 않았다.

## 구성
| 경로 | 내용 |
|---|---|
| `sim.py` | 1차원 종방향 시뮬레이터: 센서 모델, 장애물별 칼만 퓨전, TTC / MPC / 지연 보상 MPC / 종류별 정책, 로봇 모델, 스윕 |
| `mission_demo.py` | 로그의 경로 위에 장애물 사건을 놓고 종류별 속도 정책을 보여 주는 미션 시뮬레이션 (그림, GIF) |
| `sim_live.py` | 슬라이더로 파라미터를 바꿔 보는 창 |
| `matlab/` | MATLAB 이식 (`mpc`, `ttc` 까지. 지연 보상 MPC 와 종류별 정책은 없음) |
| `calibrate_params.py` | 실제 로그에서 시뮬레이터 파라미터 근거값 추정 |
| `ground.py`, `depth_clearance.py`, `depth_map.py`, `frames.py`, `make_ego.py`, `fusion_clearance.py` | D435 depth 와 라이다 전방 거리, 지면 평면, 로봇 속도, 1차원 퓨전 |
| `kalman.py`, `ttc.py`, `speed_controller.py`, `test_*.py` | 기본 구성요소와 테스트 |
| `cpp/` | C++ 재생 코드 (라이다 SDK 필요, 이 저장소에는 포함하지 않음) |
| `sim_out3/` | 최신 스윕 결과 (`sweep`, `stress`, `robust`, `robust_dc`) |
| `mission_out/` | 미션 시뮬레이션 결과 |
| `paper/` | 논문 초안(`speed_fusion_draft.md`, `.docx`)과 수식·파이프라인 문서(`pipeline_and_formulas.md`) |

## 실행
```
pip install -r requirements.txt matplotlib
python sim.py demo oncoming ctrl=mpc_dc sensor=fused out.png
python sim.py sweep sim_out3        # stress, robust, robust_dc 도 같은 방식
python mission_demo.py <lidar_poses.csv> mission_out
```
제어기: `ttc`, `mpc`, `mpc_dc`(지연 보상), `mpc_cls`(종류별 정책). 센서: `fused`, `lidar`, `depth`.

## 포함하지 않은 것
- 라이다 SDK (`Valeo_Scala_C++_SDK/`): 라이선스 때문에 직접 받아 둘 것.
- 원본 센서 로그, `lidar_poses.csv`: 크기와 개인정보(GPS 등) 때문에 제외.
- 지령 방식 결함이 있던 이전 결과(`sim_out`, `sim_out2`).
