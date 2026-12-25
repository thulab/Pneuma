# Pneuma variable reference

## A320 and A321 bleed air and environmental control system (ECS)

- The A320 subsets are `320-DIFF`, `320-HPV`, `320-PRV`, `320-WEAV`, and `320-LOW`.
- The A321 subsets are `321-DIFF` and `321-WEAV`.

| Field | English meaning | Chinese meaning | Unit | Type |
| --- | --- | --- | --- | --- |
| `time` | Time within the flight | 航班内累计时间 | ns | Continuous |
| `n21` | Engine 1 high-pressure rotor speed (N2) | 1 发 N2 转速（高压转子转速） | % | Continuous |
| `n22` | Engine 2 high-pressure rotor speed (N2) | 2 发 N2 转速（高压转子转速） | % | Continuous |
| `bmps1` | Engine 1 bleed manifold pressure | 1 发引气总管压力 | psi | Continuous |
| `bmps2` | Engine 2 bleed manifold pressure | 2 发引气总管压力 | psi | Continuous |
| `precool_press1` | Engine 1 precooler inlet pressure | 1 发预冷器进口压力 | psi | Continuous |
| `precool_press2` | Engine 2 precooler inlet pressure | 2 发预冷器进口压力 | psi | Continuous |
| `flight_phase` | Flight phase | 飞行阶段 | Code (0–13) | Categorical |
| `prv_eng1_r` | Engine 1 bleed pressure regulating valve (PRV) not fully closed | 1 发调压阀 PRV 位置反馈 | — | Binary (0 or 1) |
| `prv_eng2_r` | Engine 2 bleed pressure regulating valve (PRV) not fully closed | 2 发调压阀 PRV 位置反馈 | — | Binary (0 or 1) |
| `hpv_eng1_r` | Engine 1 high-pressure bleed valve (HPV) not fully closed | 1 发高压引气阀 HPV 位置反馈 | — | Binary (0 or 1) |
| `hpv_eng2_r` | Engine 2 high-pressure bleed valve (HPV) not fully closed | 2 发高压引气阀 HPV 位置反馈 | — | Binary (0 or 1) |
| `precool_temp1` | Engine 1 precooler outlet temperature | 1 发预冷器出口温度 | °C | Continuous |
| `precool_temp2` | Engine 2 precooler outlet temperature | 2 发预冷器出口温度 | °C | Continuous |
| `pack1_ram_i_dr` | Pack 1 ram air inlet door position | 1 号组件冲压空气进气门位置 | % | Continuous |
| `pack1_ram_o_dr` | Pack 1 ram air outlet door position | 1 号组件冲压空气出气门位置 | % | Continuous |
| `pack2_ram_i_dr` | Pack 2 ram air inlet door position | 2 号组件冲压空气进气门位置 | % | Continuous |
| `pack2_ram_o_dr` | Pack 2 ram air outlet door position | 2 号组件冲压空气出气门位置 | % | Continuous |

## 787-CAC — Cabin air conditioning and temperature control system (CACTCS)

| Field | English meaning | Chinese meaning | Unit | Type |
| --- | --- | --- | --- | --- |
| `time` | Time within the flight | 时间 | ns | Continuous |
| `flight_phase` | Flight phase | 飞行阶段 | Code | Categorical |
| `alt_std` | Pressure altitude referenced to standard atmospheric pressure | 标准气压高度 | ft | Continuous |
| `ias` | Computed airspeed (corrected airspeed) | 计算空速（校正空速） | kt | Continuous |
| `caslcac1oupresmp_01` | Left cabin air compressor 1 outlet pressure | 左·座舱空气压缩机 1 出口压力 | psia | Continuous |
| `caslcac1outempmp_01` | Left cabin air compressor 1 outlet temperature | 左·座舱空气压缩机 1 出口温度 | °C or °F | Continuous |
| `caslcac1rpmpm_ctl_01` | Left cabin air compressor 1 rotational speed | 左·座舱空气压缩机 1 转速 | rpm | Continuous |
| `caslcac1surgemp_c_01` | Left cabin air compressor 1 surge margin | 左·座舱空气压缩机 1 喘振裕度 | % | Continuous |
| `caslcac2oupresmp_01` | Left cabin air compressor 2 outlet pressure | 左·座舱空气压缩机 2 出口压力 | psia | Continuous |
| `caslcac2outempmp_01` | Left cabin air compressor 2 outlet temperature | 左·座舱空气压缩机 2 出口温度 | °C or °F | Continuous |
| `caslcac2rpmpm_ctl_01` | Left cabin air compressor 2 rotational speed | 左·座舱空气压缩机 2 转速 | rpm | Continuous |
| `caslcac2surgemp_c_01` | Left cabin air compressor 2 surge margin | 左·座舱空气压缩机 2 喘振裕度 | % | Continuous |
| `caslpackcotempmp_01` | Left pack compressor outlet temperature | 左·组件压缩机出口温度 | °C or °F | Continuous |
| `casrcac1oupresmp_01` | Right cabin air compressor 1 outlet pressure | 右·座舱空气压缩机 1 出口压力 | psia | Continuous |
| `casrcac1outempmp_01` | Right cabin air compressor 1 outlet temperature | 右·座舱空气压缩机 1 出口温度 | °C or °F | Continuous |
| `casrcac1rpmpm_ctl_01` | Right cabin air compressor 1 rotational speed | 右·座舱空气压缩机 1 转速 | rpm | Continuous |
| `casrcac1surgemp_c_01` | Right cabin air compressor 1 surge margin | 右·座舱空气压缩机 1 喘振裕度 | % | Continuous |
| `casrcac2oupresmp_01` | Right cabin air compressor 2 outlet pressure | 右·座舱空气压缩机 2 出口压力 | psia | Continuous |
| `casrcac2outempmp_01` | Right cabin air compressor 2 outlet temperature | 右·座舱空气压缩机 2 出口温度 | °C or °F | Continuous |
| `casrcac2rpmpm_ctl_01` | Right cabin air compressor 2 rotational speed | 右·座舱空气压缩机 2 转速 | rpm | Continuous |
| `casrcac2surgemp_c_01` | Right cabin air compressor 2 surge margin | 右·座舱空气压缩机 2 喘振裕度 | % | Continuous |
| `casrpackcotempmp_01` | Right pack compressor outlet temperature | 右·组件压缩机出口温度 | °C or °F | Continuous |

The temperature entries retain both scales listed in the parameter reference. The loader reads the recorded values without unit conversion.

## 777-PRSOV — Air supply and air conditioning system (ASCS)

| Field | English meaning | Chinese meaning | Unit | Type |
| --- | --- | --- | --- | --- |
| `time` | Time within the flight | 时间 | ns | Continuous |
| `flight_phase` | Flight phase | 飞行阶段 | Code | Categorical |
| `n22` | Engine 2 high-pressure rotor speed (N2) | 2 发 N2 转速 | % | Continuous |
| `n21` | Engine 1 high-pressure rotor speed (N2) | 1 发 N2 转速 | % | Continuous |
| `e60031500r` | Right ASCS duct pressure (pi) | 右空调管道压力（pi） | psig | Continuous |
| `e60031500l` | Left ASCS duct pressure (pi) | 左空调管道压力（pi） | psig | Continuous |
| `e60041500r` | Right ASCS duct pressure (pm) | 右空调管道压力（pm） | psig | Continuous |
| `e60041500l` | Left ASCS duct pressure (pm) | 左空调管道压力（pm） | psig | Continuous |
| `e60091515l` | Left high-pressure shutoff valve (HPSOV) actual position | 左高压关断活门实际位置 | — | Binary |
| `e60091515r` | Right high-pressure shutoff valve (HPSOV) actual position | 右高压关断活门实际位置 | — | Binary |
