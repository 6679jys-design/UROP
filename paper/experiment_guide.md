# 직접 실험하는 방법

모든 명령은 `romob` 폴더에서 실행한다. 파이썬은 numpy, matplotlib 이 있는 가상환경을 쓴다.

```powershell
cd C:\Users\6679j\OneDrive\HI-RACE\2026-02\UROP\romob
```

```powershell
$py = "C:\Users\6679j\OneDrive\Desktop\ROMOMO\romob\.venv\Scripts\python.exe"
```

## 1. 한 번 돌려서 그림 보기

```powershell
& $py sim.py demo oncoming ctrl=mpc sensor=priority lidar_blk_s=4 my_run.png
```

- 시나리오: `static`(정지 물체), `oncoming`(마주 옴), `lead`(느린 선행자), `popout`(갑자기 나타남), `stopper`(걷다 멈춤), `two`(연속 2개)
- `ctrl=` : `ttc`, `mpc`, `mpc_dc`(지연 보상), `mpc_cls`(종류별 속도)
- `sensor=` : `lidar`, `depth`, `fused`(측정 융합), `priority`(라이다 우선 선택 융합)
- `seed=` : 난수 시드. 한 번의 결과는 우연일 수 있으니 결론은 2번(반복)으로 낸다.
- 아래 표의 값은 `이름=값` 으로 덧붙인다.

## 2. 전체 비교 (조건 x 센서 x 제어기)

```powershell
& $py compare_fusion.py my_cmp 12 latency=0.3 v_cruise=1.2
```

`my_cmp` 폴더에 `compare.csv`, `fill_v.csv`, `compare.png` 가 생긴다. 12 는 반복 횟수(3 이면 빨리 훑기).
`이름=값` 은 모든 조건에 적용되지만, 조건 자체가 같은 값을 정하면 조건 쪽이 우선한다.

## 3. 바꿀 값

### (1) 로봇에서 재서 넣어야 하는 값 (가장 먼저)
| 이름 | 지금 값 | 뜻 | 재는 법 |
|---|---|---|---|
| `latency` | 0.15 s | 지령 후 반응 시작까지 | 속도 계단 지령 로그에서 속도가 움직이기 시작한 시각 |
| `tau` | 0.3 s | 속도가 따라오는 1차 지연 | 계단 응답에서 목표의 63% 에 닿는 시간 - latency |
| `a_max`, `ctrl_a_max` | 0.8 | 실제 / 제어기가 믿는 최대 가속 [m/s^2] | 계단 응답 기울기 |
| `d_max`, `ctrl_d_max` | 1.5 | 실제 / 제어기가 믿는 최대 감속 | 정지 지령 후 속도 기울기 |
| `v_cruise` | 1.0 m/s | 평상시 속도 | 운용 목표 |

`d_max` 만 낮추고 `ctrl_d_max` 를 두면 "제어기가 제동력을 과신하는" 실험이 된다.

### (2) 안전과 속도의 균형
| 이름 | 지금 값 | 키우면 |
|---|---|---|
| `d_safe` | 1.0 m | 더 멀리서 정지. 위반 판정 기준도 같이 바뀐다 |
| `margin` | 0.4 m | MPC 가 더 보수적 |
| `ttc_free` / `ttc_stop` | 6.0 / 2.0 s | TTC 제어기가 더 일찍 감속 / 정지 |
| `sigma_k` | 2.0 | 거리 불확실성에 더 크게 대비 (MPC) |
| `w_v`, `w_a`, `w_j` | 1.0, 0.2, 0.5 | 속도 추종 / 가속 억제 / 급변 억제 |

### (3) 센서 상태
| 이름 | 지금 값 | 뜻 |
|---|---|---|
| `lidar_dropout`, `depth_dropout` | 0.01, 0.12 | 측정이 무작위로 빠질 확률 |
| `lidar_blk_s`, `depth_blk_s`, `blk_period` | 0, 0, 5 s | `blk_period` 마다 몇 초 연속으로 끊김 |
| `noise_scale` | 1.0 | 거리 잡음 배수 |
| `false_pos` | 0.01 | 가짜 장애물 확률 |
| `lidar_range`, `depth_range` | 30, 8 m | 감지 거리 |

### (4) 우선순위 융합 (`sensor=priority`)
| 이름 | 지금 값 | 뜻 |
|---|---|---|
| `prio_closer` | 1.0 m | depth 가 라이다보다 이만큼 가까우면 depth 거리에 반응. 작게 하면 depth 에 더 민감 |
| `fill_v` | `min` | depth 거리를 쓸 때 속도 가정: `static`, `depth`, `min` |

### (5) 칼만 트랙
`qa`(1.0, 속도 변화 허용), `gate`(9.0), `gate_abs`(1.0 m), `confirm_hits`/`confirm_win`(5개/0.4 s), `max_miss_s`(0.5 s).
`confirm_hits` 를 줄이면 빨리 반응하지만 가짜 장애물에 약해진다.

## 4. 실험 순서 제안
1. 로봇에서 (1)을 재서 넣고 `compare_fusion.py` 를 다시 돌린다.
2. 한 번에 값 하나만 바꾼다. 비교는 같은 `seed` 반복 수로.
3. 충돌, 위반, 최소 간격과 함께 **완주 시간**도 본다. 무조건 느리면 안전해 보인다.
4. 충돌 1회는 비율 0.014 (72회 중 1회)다. 이 정도 차이는 우열로 보지 않는다.

## 5. 실차 코드는 아직 다르다
`cpp/src/alley_main.cpp` 는 **라이다 단독 + 종류별 정책 + 지연 보상 MPC** 이며 depth, 우선순위 융합, 대피 속도 결정이 없다 (TTC 는 CSV 에 기록만 한다).
`cpp/include/alley/mpc.hpp` 는 같은 입력 3,000개에서 `sim.py` 의 `MpcCtrl`, `MpcClsCtrl` 과 지령이 일치했다(최대 차이 4e-13, 종류 판정 불일치 0).
정책 값은 `policyFor()`, 판정 기준(폭 1.2 m, 0.3 m/s)은 `classifyObstacle()` 에 있다.
통로 폭이 1.6 m 라 비스듬히 걸친 차량은 좁게 보여 사람으로 판정될 수 있다(사람 정책은 차량보다 덜 보수적이다).
추적기는 시뮬레이터와 다르므로(확정 조건, 잡음) 같은 장면에서 같은 거리·속도가 나온다는 뜻은 아니다.

주의:
- 지령(`v_cmd`)은 화면과 `logs/` 에 기록만 하고 로봇에 보내지 않는다.
- 로봇 속도 입력이 없어 **로봇이 지령을 따른다고 가정한 추정값**(`v_ego_est_mps`)을 쓴다. 수동 주행 중이면 장애물 절대속도가 틀린다.
- 전방 통로(`roi_half_w` 0.8 m)만 본다. 거리는 센서 원점 기준이다.

값은 소스에 있고 바꾸면 다시 빌드해야 한다: `alley_main.cpp` 의 `roi_len`, `roi_half_w`, `z_min/z_max`, `d_safe`,
`mpc.hpp` 의 `MpcParams` (`v_cruise, a_max, d_max, margin, sigma_k, w_v, w_a, w_j, latency, tau`).
