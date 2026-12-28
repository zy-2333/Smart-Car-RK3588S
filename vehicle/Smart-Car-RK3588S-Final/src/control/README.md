# 从路径计算转向

[源码导读](../README.md) · [控制实现](control.cpp) · [输出封装](../io/command_utils.cpp)

`computeControlOutputByPath` 在图像上按预瞄高度采样中线横坐标，减去画面中心得到横向误差。近处采样点按图像高度与预瞄比例归一化。启用远点权重时，两处误差先加权。默认 `speed_pd` 有 10 档，所有档位的 `far_weight` 都是 0。

`updatePdParams` 选择离当前速度最近的参数档，同时更新预瞄比例、增益和弯道系数。`computeSteeringPD` 对归一化误差取反正切，再用一阶滤波得到 `e`。转向输出的主要计算如下。

```text
de = (e - e_prev) / dt
u  = kp * e + kp2 * e * abs(e) + kd * de
```

首次调用时微分项为 0，后续 `dt` 限在 0.001 到 0.1 秒之间，`u` 限在 ±0.535。检查振荡时可同时记录当前速度档、近点横坐标、滤波后误差、微分项和限幅前后的输出。不要直接将车端速度参数解读为米每秒。
