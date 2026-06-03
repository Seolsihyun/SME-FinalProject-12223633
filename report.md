# Safety-Gated Residual-Corrected Robust Multilateration

- 이름: 설시현
- 학번: 12223633

## 1. 모티베이션 & 인트로

중간발표에서는 WiFi와 UWB 측정값의 mean, median, variance를 이용하여 실내 위치를 추정하였다. 당시 알고리즘은 RandomForest fingerprint로 1차 위치를 구하고, 같은 위치의 WiFi/UWB pair 중 더 일관적인 값을 선택한 뒤 robust multilateration으로 보정하는 구조였다. 이 방식은 주어진 중간발표 데이터에서는 효과가 있었지만, 최종 프로젝트 데이터는 18개 기지국의 RTT 추정값 d_hat과 기지국 좌표 BS_positions가 주어지는 구조이므로 WiFi/UWB pair selection을 그대로 사용할 수 없었다.

따라서 최종 알고리즘은 특정 센서 종류를 고르는 방식이 아니라, 각 기지국 anchor의 측정 오차 특성을 학습하고, 거리 방정식의 물리적 구조를 유지하는 방향으로 재설계하였다. 기본 삼변측량은 d_hat을 그대로 사용해 위치를 추정하기 때문에, 일부 anchor의 NLOS 오차나 큰 거리 오차가 전체 위치를 크게 흔든다. 본 알고리즘은 이 문제를 해결하기 위해 anchor별 bias 보정, robust WLS, residual correction, 그리고 safety gate를 결합하였다.

최종적으로 사용한 알고리즘은 Safety-Gated Residual-Corrected Robust Multilateration이다. 핵심 아이디어는 먼저 anchor별 bias와 scale을 학습하여 d_hat을 보정하고, robust WLS로 물리적으로 일관적인 1차 위치를 구한 뒤, 남아 있는 residual pattern으로 위치 보정량을 추정하는 것이다. 다만 residual correction이 항상 좋은 방향으로 작동하는 것은 아니므로, correction 이후의 robust objective가 크게 나빠지지 않고 correction 크기가 과도하지 않을 때만 적용하는 safety gate를 추가하였다.

## 2. 알고리즘 설명

사용자 위치를 x, i번째 기지국 위치를 b_i, 측정 거리값을 d_i라고 하면 이상적인 거리 관계는 ||x-b_i|| = d_i이다. 실제 측정값에는 bias와 NLOS 오차가 포함되므로 모든 anchor의 거리식을 동시에 만족시키기는 어렵다. 따라서 본 알고리즘은 잔차 r_i(x) = ||x-b_i|| - d_i를 최소화하는 최적화 문제로 위치를 추정한다.

첫 번째 단계는 anchor calibration이다. 학습 데이터에는 정답 위치 p가 포함되어 있으므로, 각 학습 샘플에서 실제 거리 ||p-b_i||를 계산할 수 있다. 이후 e_i = d_hat_i - ||p-b_i||를 구하고, anchor별 median error를 bias로 사용하였다. 또한 MAD를 이용해 anchor별 scale sigma_i를 추정하였다. test 단계에서는 d_hat_i - bias_i를 보정 거리로 사용하고, sigma_i가 작은 anchor에는 더 큰 weight를 부여하였다.

두 번째 단계는 robust WLS이다. 보정된 거리 d_i와 anchor weight w_i를 이용하여 sum_i w_i rho((||x-b_i||-d_i)/sigma_i)를 최소화하였다. 여기서 rho는 큰 residual의 영향력을 제한하는 robust loss이다. 이 단계는 일반 least squares와 달리 일부 anchor가 크게 틀려도 전체 위치가 한 anchor에 끌려가지 않도록 한다. 초기 위치는 선형화된 multilateration, anchor centroid, 가까운 anchor 기반 centroid를 함께 사용하고, 그중 robust objective가 가장 낮은 결과를 선택하였다.

세 번째 단계는 residual correction이다. robust WLS 이후에도 특정 anchor 조합에서 반복적으로 비슷한 방향의 위치 오차가 남는 경우가 있었다. 이를 보정하기 위해 robust WLS 위치에서 각 anchor까지의 예측 거리와 보정 거리의 차이, 즉 residual vector를 feature로 사용하였다. residual vector, 절댓값 residual, normalized residual, 보정 거리 패턴, 가까운 anchor mask, robust WLS 위치 등을 입력으로 하여 true position minus robust WLS position을 학습하였다. 이 단계는 단순 fingerprint가 아니라 물리 기반 추정 이후 남은 오차를 학습하는 구조이다.

네 번째 단계는 safety gate이다. residual correction을 모든 샘플에 무조건 적용하면 평균 오차는 줄어들 수 있지만, 일부 샘플에서는 보정 방향이 잘못되어 큰 오차가 생길 수 있다. 따라서 correction 후보 위치 x_corr와 robust WLS 위치 x_base를 비교하였다. robust objective J(x)를 계산한 뒤, J(x_corr) <= 1.16 J(x_base)를 만족하고 ||x_corr-x_base|| <= 5.0일 때만 correction을 적용하였다. 이 조건을 통과하지 못하면 기존 robust WLS 결과를 유지하였다. 이 방식은 residual correction의 장점은 유지하면서도 위험한 보정으로 인한 큰 오차를 억제한다.

## 3. Agent AI 활용 방안

본 프로젝트에서 Agent AI는 알고리즘을 대신 선택하거나 결과를 해석해 주는 도구가 아니라, 실험 방향을 정리하고 후보 알고리즘을 비교하기 위한 보조 도구로 사용하였다. 중간발표 알고리즘의 한계를 정리하는 과정에서 AI를 이용해 WiFi/UWB pair selection, RandomForest fingerprint, robust multilateration의 장단점을 비교하였다. 이후 최종 데이터 구조가 d_hat과 18개 anchor 중심이라는 점을 바탕으로, RandomForest 중심 접근보다 anchor calibration과 robust optimization이 더 적합하다는 방향을 도출하였다.

구현 단계에서는 AI를 통해 residual, robust loss, IRLS, safety gate 같은 개념을 정리하고, 코드 구조를 점검하였다. 그러나 어떤 알고리즘을 최종적으로 사용할지, 어떤 지표를 기준으로 개선 여부를 판단할지, 어떤 결과를 보고서에 반영할지는 직접 실험 결과를 확인하며 결정하였다. 특히 residual correction을 무조건 적용했을 때 최대 오차가 증가하는 문제를 발견한 뒤, 이를 해결하기 위해 safety gate를 추가한 것은 실험 결과 분석을 바탕으로 한 보완이다.

따라서 AI의 역할은 아이디어 정리, 구현 검토, 보고서 문장 정돈에 한정하였다. 최종 알고리즘의 핵심 구조는 중간발표 실험의 문제점과 최종 데이터 구조를 비교하면서 직접 정한 것이며, 성능 비교 역시 제공 데이터에 대한 5-fold cross validation 결과를 기반으로 판단하였다.

## 4. 결과 도출 & 디스커션

제공된 데이터에 대해 5-fold cross validation으로 성능을 평가하였다. 단순 삼변측량 baseline은 d_hat을 그대로 거리로 사용하여 위치를 추정한 결과이고, 이후 단계별로 bias 보정, robust WLS, residual correction, safety gate를 추가하였다. 평가지표는 평균 오차, 중앙값 오차, RMSE, 90% 오차, 최대 오차를 사용하였다.

| Algorithm | Mean error | Median error | RMSE | 90% error | Max error |
|---|---:|---:|---:|---:|---:|
| Trilateration only | 23.177 | 21.725 | 24.971 | 33.588 | 85.548 |
| Previous final hybrid | 6.296 | 5.808 | 7.364 | 10.629 | 32.872 |
| Unconditional residual correction | 5.825 | 4.977 | 7.095 | 10.557 | 37.793 |
| Safety-gated residual correction | 5.819 | 5.119 | 6.978 | 10.457 | 32.872 |

삼변측량만 사용했을 때 평균 오차는 23.177이었다. 이는 d_hat에 포함된 anchor별 bias와 NLOS 오차를 그대로 사용하면 위치 추정이 크게 흔들린다는 것을 보여준다. 기존 최종 hybrid 알고리즘은 평균 오차를 6.296까지 줄였고, 이는 anchor 보정과 robust optimization이 단순 삼변측량보다 훨씬 안정적임을 의미한다.

Residual correction을 무조건 적용하면 평균 오차는 5.825로 더 줄었고 중앙값 오차도 4.977까지 감소하였다. 그러나 최대 오차가 37.793으로 증가하였다. 이는 residual correction이 일반적인 샘플에서는 오차를 줄이지만, 일부 샘플에서는 잘못된 방향으로 위치를 보정할 수 있음을 의미한다. 이 결과를 통해 correction을 항상 적용하는 구조에는 한계가 있음을 확인하였다.

Safety-gated residual correction은 이러한 문제를 보완하기 위해 도입하였다. 이 방식은 correction 후보가 robust objective를 크게 악화시키지 않고 이동량도 과도하지 않을 때만 적용한다. 그 결과 평균 오차는 5.819로 가장 낮았고, RMSE는 6.978로 개선되었으며, 90% 오차도 10.457로 가장 낮았다. 최대 오차 역시 32.872로 유지되어, 무조건 correction 방식에서 발생했던 큰 오차 증가 문제를 줄였다.

본 알고리즘의 장점은 세 가지이다. 첫째, anchor별 bias와 scale을 이용해 측정 거리의 구조적 오차를 보정한다. 둘째, robust WLS를 통해 일부 큰 residual을 가진 anchor의 영향력을 줄인다. 셋째, residual correction을 추가하되 safety gate를 통해 위험한 보정은 차단한다. 이 구조는 단순히 학습 데이터의 위치 패턴을 외우는 fingerprint 방식보다 설명 가능성이 높고, 거리 기반 물리 모델을 유지한다.

한계도 존재한다. residual correction model은 학습 데이터에서 관찰된 residual pattern을 기반으로 하므로, 완전히 다른 환경에서는 correction의 효과가 줄어들 수 있다. 또한 safety gate 기준인 objective tolerance와 correction magnitude threshold는 경험적으로 정한 값이므로, 데이터가 바뀌면 추가 튜닝이 필요할 수 있다. 향후에는 gate 기준을 고정 임계값이 아니라 correction uncertainty나 residual distribution에 따라 동적으로 조정하는 방향으로 개선할 수 있다.

## 5. Reference

본 알고리즘은 하나의 논문을 그대로 구현한 것이 아니라, 거리 기반 multilateration, weighted least squares, robust estimation, IRLS, consensus-based outlier handling의 아이디어를 본 데이터 구조에 맞게 결합한 것이다. 참고한 문헌과 본 알고리즘에서 활용한 부분은 다음과 같다.

| Reference | Used idea | Difference in this project |
|---|---|---|
| P. J. Huber, “Robust Estimation of a Location Parameter,” The Annals of Mathematical Statistics, 1964. | 큰 오차가 전체 추정을 지배하지 않도록 robust estimation 개념을 참고하였다. | 본 프로젝트에서는 위치 파라미터 직접 추정보다 anchor residual에 robust loss를 적용하는 방식으로 사용하였다. |
| P. W. Holland and R. E. Welsch, “Robust Regression Using Iteratively Reweighted Least-Squares,” Communications in Statistics, 1977. | residual 크기에 따라 weight를 조정하는 IRLS 관점을 참고하였다. | 본 프로젝트에서는 회귀계수 추정이 아니라 anchor별 거리 residual의 영향력을 줄이는 방식으로 변형하였다. |
| M. A. Fischler and R. C. Bolles, “Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography,” Communications of the ACM, 1981. | 일부 잘못된 측정값이 있어도 일관적인 subset 또는 후보를 선택하는 consensus 개념을 참고하였다. | 본 프로젝트에서는 완전한 RANSAC을 구현하기보다, 여러 초기 위치 후보와 robust objective를 비교하는 방식으로 단순화하였다. |
| General multilateration and weighted least-squares localization methods | anchor 위치와 거리 측정값으로 사용자 위치를 추정하는 기본 수식 구조를 참고하였다. | 단순 거리식만 풀지 않고, anchor별 bias calibration, residual correction, safety gate를 추가하였다. |

Huber의 robust estimation은 오염된 데이터에서 큰 오차의 영향력을 줄이는 대표적인 robust estimation 연구이며, 본 알고리즘에서 큰 residual의 영향력을 제한하는 근거로 사용하였다. Holland and Welsch의 IRLS 연구는 robust regression에서 반복적으로 weight를 갱신하는 계산 방법을 다루며, 본 알고리즘의 residual reweighting 개념과 연결된다. Fischler and Bolles의 RANSAC 연구는 outlier가 포함된 데이터에서 일관적인 모델을 찾는 대표적인 consensus 방법이며, 본 프로젝트에서는 그 아이디어를 초기 위치 후보 선택과 safety gate 개념으로 변형하였다.

따라서 본 알고리즘의 차별점은 기존 robust estimation이나 RANSAC을 그대로 적용한 것이 아니라, RTT 기반 실내 측위 데이터의 anchor residual 구조에 맞춰 bias correction, robust WLS, residual correction, safety gate를 하나의 pipeline으로 결합했다는 점이다.
