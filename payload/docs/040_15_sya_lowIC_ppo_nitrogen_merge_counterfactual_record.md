# 040_15 SYA lowIC PPO 施氮合并反事实审计记录

## 结论先留空

本任务只做反事实模拟和表格整理，不在脚本内替代科研判断。请根据下表判断频繁 N40 是否必要。

## 固定边界

- 不训练 PPO/DQN。
- 原 PPO 使用 040_13 ckpt25k、040_14 权威 daily CSV。
- 合并方案保持 PPO 原灌溉日期/总量不变，只改变施氮次数和日期。
- 所有合并方案总施氮量均为 N240。
- 使用 lowIC 输入目录。

## 方案均值差异

| scenario | n | mean_yield_delta_vs_ppo_online | min_yield_delta_vs_ppo_online | max_yield_delta_vs_ppo_online | mean_yield_delta_vs_static_original | mean_max_nstd_delta_vs_ppo_online | mean_n_event_count_delta_vs_ppo_online |
| --- | --- | --- | --- | --- | --- | --- | --- |
| n_merge_2_early | 10 | -2114.5877 | -5573.3151 | 146.3904 | -4.8629 | -0.0003 | -4.0 |
| n_merge_3_early | 10 | -2112.3834 | -5573.0875 | 148.0615 | -2.6586 | -0.0003 | -3.0 |
| n_merge_3_mid | 10 | -2105.4484 | -5564.2148 | 143.1421 | 4.2764 | -0.0003 | -3.0 |
| ppo_static_original | 10 | -2109.7248 | -5571.4285 | 149.8413 | 0.0 | -0.0003 | 0.0 |

## 逐年差异

| year | scenario | yield_delta_vs_ppo_online_kg_ha | biomass_delta_vs_ppo_online_kg_ha | max_wspd_delta_vs_ppo_online | max_nstd_delta_vs_ppo_online | pfp_n_delta_vs_ppo_online | n_event_count_delta_vs_ppo_online | i_total_delta_mm | n_total_delta_kg_ha | yield_delta_vs_static_original_kg_ha | max_nstd_delta_vs_static_original |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2014 | ppo_static_original | -5267.9065 | -5689.248 | 0.5169 | 0.0 | -21.9362 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2014 | n_merge_3_early | -5269.1101 | -5691.6333 | 0.5169 | 0.0 | -21.9362 | -3 | 0.0 | 0.0 | -1.2036 | 0.0 |
| 2014 | n_merge_2_early | -5270.1019 | -5693.6609 | 0.5169 | 0.0 | -21.9362 | -4 | 0.0 | 0.0 | -2.1954 | 0.0 |
| 2014 | n_merge_3_mid | -5262.7856 | -5682.467 | 0.5169 | 0.0 | -21.9362 | -3 | 0.0 | 0.0 | 5.1208 | 0.0 |
| 2015 | ppo_static_original | -5123.2782 | -5493.2153 | 0.7338 | 0.0 | -21.3408 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2015 | n_merge_3_early | -5137.7289 | -5513.6389 | 0.7347 | 0.0 | -21.4408 | -3 | 0.0 | 0.0 | -14.4507 | 0.0 |
| 2015 | n_merge_2_early | -5140.318 | -5517.6624 | 0.7349 | 0.0 | -21.4408 | -4 | 0.0 | 0.0 | -17.0398 | 0.0 |
| 2015 | n_merge_3_mid | -5120.2917 | -5488.7415 | 0.7336 | 0.0 | -21.3408 | -3 | 0.0 | 0.0 | 2.9865 | 0.0 |
| 2016 | ppo_static_original | 19.3951 | 69.3701 | 0.0 | 0.0 | 0.1206 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2016 | n_merge_3_early | 18.5376 | 65.9717 | 0.0 | 0.0 | 0.1206 | -3 | 0.0 | 0.0 | -0.8575 | 0.0 |
| 2016 | n_merge_2_early | 17.6196 | 62.3608 | 0.0 | 0.0 | 0.1206 | -4 | 0.0 | 0.0 | -1.7755 | 0.0 |
| 2016 | n_merge_3_mid | 20.2545 | 73.2068 | 0.0 | 0.0 | 0.1206 | -3 | 0.0 | 0.0 | 0.8594 | 0.0 |
| 2017 | ppo_static_original | -5571.4285 | -8425.8777 | 0.3913 | 0.0 | -23.2308 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2017 | n_merge_3_early | -5573.0875 | -8427.7039 | 0.3913 | 0.0 | -23.2308 | -3 | 0.0 | 0.0 | -1.6589 | 0.0 |
| 2017 | n_merge_2_early | -5573.3151 | -8428.1213 | 0.3913 | 0.0 | -23.2308 | -4 | 0.0 | 0.0 | -1.8866 | 0.0 |
| 2017 | n_merge_3_mid | -5564.2148 | -8417.4457 | 0.3913 | 0.0 | -23.2308 | -3 | 0.0 | 0.0 | 7.2137 | 0.0 |
| 2018 | ppo_static_original | -256.0168 | -236.2683 | 0.6238 | 0.0 | -1.0252 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2018 | n_merge_3_early | -255.5975 | -235.9082 | 0.6234 | 0.0 | -1.0252 | -3 | 0.0 | 0.0 | 0.4193 | 0.0 |
| 2018 | n_merge_2_early | -255.199 | -234.9207 | 0.6232 | 0.0 | -1.0252 | -4 | 0.0 | 0.0 | 0.8179 | 0.0 |
| 2018 | n_merge_3_mid | -256.1713 | -238.2324 | 0.6236 | 0.0 | -1.0252 | -3 | 0.0 | 0.0 | -0.1544 | 0.0 |
| 2019 | ppo_static_original | -1597.1716 | -1514.3384 | 0.858 | 0.0 | -6.6705 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2019 | n_merge_3_early | -1599.574 | -1516.6699 | 0.8581 | 0.0 | -6.6705 | -3 | 0.0 | 0.0 | -2.4023 | 0.0 |
| 2019 | n_merge_2_early | -1601.0333 | -1518.0151 | 0.8581 | 0.0 | -6.6705 | -4 | 0.0 | 0.0 | -3.8617 | 0.0 |
| 2019 | n_merge_3_mid | -1590.5475 | -1508.5046 | 0.8578 | 0.0 | -6.6705 | -3 | 0.0 | 0.0 | 6.6241 | 0.0 |
| 2020 | ppo_static_original | -2098.6792 | -3383.4839 | 0.883 | -0.0027 | -8.7531 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2020 | n_merge_3_early | -2099.4989 | -3384.4446 | 0.883 | -0.0027 | -8.7531 | -3 | 0.0 | 0.0 | -0.8197 | 0.0 |
| 2020 | n_merge_2_early | -2110.9357 | -3400.8887 | 0.8829 | -0.0027 | -8.7531 | -4 | 0.0 | 0.0 | -12.2565 | 0.0 |
| 2020 | n_merge_3_mid | -2071.5051 | -3346.9678 | 0.8831 | -0.0027 | -8.6531 | -3 | 0.0 | 0.0 | 27.1741 | 0.0 |
| 2021 | ppo_static_original | 90.2722 | 184.2371 | 0.0 | 0.0 | 0.3942 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2021 | n_merge_3_early | 87.5818 | 178.6328 | 0.0 | 0.0 | 0.3942 | -3 | 0.0 | 0.0 | -2.6904 | 0.0 |
| 2021 | n_merge_2_early | 85.7166 | 174.4824 | 0.0 | 0.0 | 0.3942 | -4 | 0.0 | 0.0 | -4.5557 | 0.0 |
| 2021 | n_merge_3_mid | 88.3276 | 180.4077 | 0.0 | 0.0 | 0.3942 | -3 | 0.0 | 0.0 | -1.9446 | 0.0 |
| 2022 | ppo_static_original | 149.8413 | 408.2605 | 0.0 | 0.0 | 0.657 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2022 | n_merge_3_early | 148.0615 | 405.708 | 0.0 | 0.0 | 0.657 | -3 | 0.0 | 0.0 | -1.7798 | 0.0 |
| 2022 | n_merge_2_early | 146.3904 | 402.1692 | 0.0 | 0.0 | 0.657 | -4 | 0.0 | 0.0 | -3.4509 | 0.0 |
| 2022 | n_merge_3_mid | 143.1421 | 393.8513 | 0.0 | 0.0 | 0.557 | -3 | 0.0 | 0.0 | -6.6992 | 0.0 |
| 2023 | ppo_static_original | -1442.276 | -896.5002 | 0.7448 | 0.0 | -6.0045 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2023 | n_merge_3_early | -1443.418 | -897.7869 | 0.7451 | 0.0 | -6.0045 | -3 | 0.0 | 0.0 | -1.142 | 0.0 |
| 2023 | n_merge_2_early | -1444.7009 | -898.9954 | 0.7455 | 0.0 | -6.0045 | -4 | 0.0 | 0.0 | -2.4249 | 0.0 |
| 2023 | n_merge_3_mid | -1440.6921 | -895.5164 | 0.7443 | 0.0 | -6.0045 | -3 | 0.0 | 0.0 | 1.5839 | 0.0 |

## 终值表

| year | scenario | final_grain_kg_ha | final_biomass_kg_ha | irrigation_event_total_mm | nitrogen_event_total_kg_ha | irrigation_event_count | nitrogen_event_count | WP_ET_kg_m3 | PFP_N_kg_kg | max_water_stress_wspd | max_nitrogen_stress_nstd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2014 | ppo_original | 10760.6775 | 19129.1943 | 150.0 | 240.0 | 4 | 6 |  |  | 0.4788 | 0.0122 |
| 2015 | ppo_original | 10905.78 | 18385.1184 | 150.0 | 240.0 | 4 | 6 |  |  | 0.0 | 0.0122 |
| 2016 | ppo_original | 7939.0582 | 15326.0193 | 150.0 | 240.0 | 4 | 6 |  |  | 0.0 | 0.0152 |
| 2017 | ppo_original | 10327.3975 | 18088.5266 | 150.0 | 240.0 | 4 | 6 |  |  | 0.6087 | 0.0144 |
| 2018 | ppo_original | 8262.0453 | 15189.9182 | 150.0 | 240.0 | 4 | 6 |  |  | 0.0 | 0.017 |
| 2019 | ppo_original | 10384.9084 | 18066.0913 | 150.0 | 240.0 | 4 | 6 |  |  | 0.0 | 0.013 |
| 2020 | ppo_original | 9924.7491 | 18010.6799 | 150.0 | 240.0 | 4 | 6 |  |  | 0.0 | 0.0188 |
| 2021 | ppo_original | 10225.3894 | 16852.0276 | 150.0 | 240.0 | 4 | 6 |  |  | 0.0 | 0.0136 |
| 2022 | ppo_original | 10594.3127 | 16547.1606 | 150.0 | 240.0 | 4 | 6 |  |  | 0.0 | 0.0122 |
| 2023 | ppo_original | 10969.082 | 18552.0435 | 150.0 | 240.0 | 4 | 6 |  |  | 0.0 | 0.016 |
| 2014 | ppo_static_original | 5492.771 | 13439.9463 | 150.0 | 240.0 | 4 | 6 | 1.31 | 22.9 | 0.9957 | 0.0122 |
| 2014 | n_merge_3_early | 5491.5674 | 13437.561 | 150.0 | 240.0 | 4 | 3 | 1.31 | 22.9 | 0.9957 | 0.0122 |
| 2014 | n_merge_2_early | 5490.5756 | 13435.5334 | 150.0 | 240.0 | 4 | 2 | 1.31 | 22.9 | 0.9957 | 0.0122 |
| 2014 | n_merge_3_mid | 5497.8918 | 13446.7273 | 150.0 | 240.0 | 4 | 3 | 1.31 | 22.9 | 0.9957 | 0.0122 |
| 2015 | ppo_static_original | 5782.5018 | 12891.9031 | 150.0 | 240.0 | 4 | 6 | 1.22 | 24.1 | 0.7338 | 0.0122 |
| 2015 | n_merge_3_early | 5768.0511 | 12871.4795 | 150.0 | 240.0 | 4 | 3 | 1.22 | 24.0 | 0.7347 | 0.0122 |
| 2015 | n_merge_2_early | 5765.462 | 12867.4561 | 150.0 | 240.0 | 4 | 2 | 1.22 | 24.0 | 0.7349 | 0.0122 |
| 2015 | n_merge_3_mid | 5785.4883 | 12896.377 | 150.0 | 240.0 | 4 | 3 | 1.22 | 24.1 | 0.7336 | 0.0122 |
| 2016 | ppo_static_original | 7958.4534 | 15395.3894 | 150.0 | 240.0 | 4 | 6 | 1.63 | 33.2 | 0.0 | 0.0152 |
| 2016 | n_merge_3_early | 7957.5958 | 15391.991 | 150.0 | 240.0 | 4 | 3 | 1.63 | 33.2 | 0.0 | 0.0152 |
| 2016 | n_merge_2_early | 7956.6779 | 15388.3801 | 150.0 | 240.0 | 4 | 2 | 1.63 | 33.2 | 0.0 | 0.0152 |
| 2016 | n_merge_3_mid | 7959.3127 | 15399.2261 | 150.0 | 240.0 | 4 | 3 | 1.63 | 33.2 | 0.0 | 0.0152 |
| 2017 | ppo_static_original | 4755.9689 | 9662.6489 | 150.0 | 240.0 | 4 | 6 | 1.38 | 19.8 | 1.0 | 0.0144 |
| 2017 | n_merge_3_early | 4754.31 | 9660.8228 | 150.0 | 240.0 | 4 | 3 | 1.38 | 19.8 | 1.0 | 0.0144 |
| 2017 | n_merge_2_early | 4754.0823 | 9660.4053 | 150.0 | 240.0 | 4 | 2 | 1.38 | 19.8 | 1.0 | 0.0144 |
| 2017 | n_merge_3_mid | 4763.1827 | 9671.0809 | 150.0 | 240.0 | 4 | 3 | 1.38 | 19.8 | 1.0 | 0.0144 |
| 2018 | ppo_static_original | 8006.0284 | 14953.6499 | 150.0 | 240.0 | 4 | 6 | 1.78 | 33.4 | 0.6238 | 0.017 |
| 2018 | n_merge_3_early | 8006.4478 | 14954.01 | 150.0 | 240.0 | 4 | 3 | 1.78 | 33.4 | 0.6234 | 0.017 |
| 2018 | n_merge_2_early | 8006.8463 | 14954.9976 | 150.0 | 240.0 | 4 | 2 | 1.78 | 33.4 | 0.6232 | 0.017 |
| 2018 | n_merge_3_mid | 8005.874 | 14951.6858 | 150.0 | 240.0 | 4 | 3 | 1.78 | 33.4 | 0.6236 | 0.017 |
| 2019 | ppo_static_original | 8787.7368 | 16551.7529 | 150.0 | 240.0 | 4 | 6 | 1.83 | 36.6 | 0.858 | 0.013 |
| 2019 | n_merge_3_early | 8785.3345 | 16549.4214 | 150.0 | 240.0 | 4 | 3 | 1.83 | 36.6 | 0.8581 | 0.013 |
| 2019 | n_merge_2_early | 8783.8751 | 16548.0762 | 150.0 | 240.0 | 4 | 2 | 1.83 | 36.6 | 0.8581 | 0.013 |
| 2019 | n_merge_3_mid | 8794.361 | 16557.5867 | 150.0 | 240.0 | 4 | 3 | 1.83 | 36.6 | 0.8578 | 0.013 |
| 2020 | ppo_static_original | 7826.0699 | 14627.196 | 150.0 | 240.0 | 4 | 6 | 1.84 | 32.6 | 0.883 | 0.0162 |
| 2020 | n_merge_3_early | 7825.2502 | 14626.2354 | 150.0 | 240.0 | 4 | 3 | 1.84 | 32.6 | 0.883 | 0.0162 |
| 2020 | n_merge_2_early | 7813.8135 | 14609.7913 | 150.0 | 240.0 | 4 | 2 | 1.84 | 32.6 | 0.8829 | 0.0162 |
| 2020 | n_merge_3_mid | 7853.244 | 14663.7122 | 150.0 | 240.0 | 4 | 3 | 1.85 | 32.7 | 0.8831 | 0.0162 |
| 2021 | ppo_static_original | 10315.6616 | 17036.2646 | 150.0 | 240.0 | 4 | 6 | 2.2 | 43.0 | 0.0 | 0.0136 |
| 2021 | n_merge_3_early | 10312.9712 | 17030.6604 | 150.0 | 240.0 | 4 | 3 | 2.2 | 43.0 | 0.0 | 0.0136 |
| 2021 | n_merge_2_early | 10311.106 | 17026.51 | 150.0 | 240.0 | 4 | 2 | 2.2 | 43.0 | 0.0 | 0.0136 |
| 2021 | n_merge_3_mid | 10313.717 | 17032.4353 | 150.0 | 240.0 | 4 | 3 | 2.2 | 43.0 | 0.0 | 0.0136 |
| 2022 | ppo_static_original | 10744.1541 | 16955.4211 | 150.0 | 240.0 | 4 | 6 | 2.26 | 44.8 | 0.0 | 0.0122 |
| 2022 | n_merge_3_early | 10742.3743 | 16952.8687 | 150.0 | 240.0 | 4 | 3 | 2.26 | 44.8 | 0.0 | 0.0122 |
| 2022 | n_merge_2_early | 10740.7031 | 16949.3298 | 150.0 | 240.0 | 4 | 2 | 2.26 | 44.8 | 0.0 | 0.0122 |
| 2022 | n_merge_3_mid | 10737.4548 | 16941.012 | 150.0 | 240.0 | 4 | 3 | 2.26 | 44.7 | 0.0 | 0.0122 |
| 2023 | ppo_static_original | 9526.806 | 17655.5432 | 150.0 | 240.0 | 4 | 6 | 2.02 | 39.7 | 0.7448 | 0.016 |
| 2023 | n_merge_3_early | 9525.6641 | 17654.2566 | 150.0 | 240.0 | 4 | 3 | 2.02 | 39.7 | 0.7451 | 0.016 |
| 2023 | n_merge_2_early | 9524.3811 | 17653.0481 | 150.0 | 240.0 | 4 | 2 | 2.02 | 39.7 | 0.7455 | 0.016 |
| 2023 | n_merge_3_mid | 9528.3899 | 17656.5271 | 150.0 | 240.0 | 4 | 3 | 2.02 | 39.7 | 0.7443 | 0.016 |

## 管理事件

| requested_year | scenario | dap | irrigation_executed_mm | nitrogen_executed_kg_ha |
| --- | --- | --- | --- | --- |
| 2014 | n_merge_2_early | 1.0 | 45.0 | 120.0 |
| 2014 | n_merge_2_early | 1.0 | 45.0 | 120.0 |
| 2014 | n_merge_2_early | 8.0 | 45.0 | 0.0 |
| 2014 | n_merge_2_early | 22.0 | 0.0 | 120.0 |
| 2014 | n_merge_2_early | 31.0 | 30.0 | 0.0 |
| 2014 | n_merge_2_early | 38.0 | 30.0 | 0.0 |
| 2014 | n_merge_3_early | 1.0 | 45.0 | 80.0 |
| 2014 | n_merge_3_early | 1.0 | 45.0 | 80.0 |
| 2014 | n_merge_3_early | 8.0 | 45.0 | 0.0 |
| 2014 | n_merge_3_early | 15.0 | 0.0 | 80.0 |
| 2014 | n_merge_3_early | 29.0 | 0.0 | 80.0 |
| 2014 | n_merge_3_early | 31.0 | 30.0 | 0.0 |
| 2014 | n_merge_3_early | 38.0 | 30.0 | 0.0 |
| 2014 | n_merge_3_mid | 1.0 | 45.0 | 80.0 |
| 2014 | n_merge_3_mid | 1.0 | 45.0 | 80.0 |
| 2014 | n_merge_3_mid | 8.0 | 45.0 | 0.0 |
| 2014 | n_merge_3_mid | 30.0 | 0.0 | 80.0 |
| 2014 | n_merge_3_mid | 31.0 | 30.0 | 0.0 |
| 2014 | n_merge_3_mid | 38.0 | 30.0 | 0.0 |
| 2014 | n_merge_3_mid | 50.0 | 0.0 | 80.0 |
| 2014 | ppo_original | 1.0 | 45.0 | 40.0 |
| 2014 | ppo_original | 8.0 | 45.0 | 40.0 |
| 2014 | ppo_original | 15.0 | 0.0 | 40.0 |
| 2014 | ppo_original | 22.0 | 0.0 | 40.0 |
| 2014 | ppo_original | 29.0 | 0.0 | 40.0 |
| 2014 | ppo_original | 31.0 | 30.0 | 0.0 |
| 2014 | ppo_original | 36.0 | 0.0 | 40.0 |
| 2014 | ppo_original | 38.0 | 30.0 | 0.0 |
| 2014 | ppo_static_original | 1.0 | 45.0 | 40.0 |
| 2014 | ppo_static_original | 1.0 | 45.0 | 40.0 |
| 2014 | ppo_static_original | 8.0 | 45.0 | 40.0 |
| 2014 | ppo_static_original | 15.0 | 0.0 | 40.0 |
| 2014 | ppo_static_original | 22.0 | 0.0 | 40.0 |
| 2014 | ppo_static_original | 29.0 | 0.0 | 40.0 |
| 2014 | ppo_static_original | 31.0 | 30.0 | 0.0 |
| 2014 | ppo_static_original | 36.0 | 0.0 | 40.0 |
| 2014 | ppo_static_original | 38.0 | 30.0 | 0.0 |
| 2015 | n_merge_2_early | 1.0 | 45.0 | 120.0 |
| 2015 | n_merge_2_early | 1.0 | 45.0 | 120.0 |
| 2015 | n_merge_2_early | 8.0 | 45.0 | 0.0 |
| 2015 | n_merge_2_early | 22.0 | 0.0 | 120.0 |
| 2015 | n_merge_2_early | 31.0 | 30.0 | 0.0 |
| 2015 | n_merge_2_early | 38.0 | 30.0 | 0.0 |
| 2015 | n_merge_3_early | 1.0 | 45.0 | 80.0 |
| 2015 | n_merge_3_early | 1.0 | 45.0 | 80.0 |
| 2015 | n_merge_3_early | 8.0 | 45.0 | 0.0 |
| 2015 | n_merge_3_early | 15.0 | 0.0 | 80.0 |
| 2015 | n_merge_3_early | 29.0 | 0.0 | 80.0 |
| 2015 | n_merge_3_early | 31.0 | 30.0 | 0.0 |
| 2015 | n_merge_3_early | 38.0 | 30.0 | 0.0 |
| 2015 | n_merge_3_mid | 1.0 | 45.0 | 80.0 |
| 2015 | n_merge_3_mid | 1.0 | 45.0 | 80.0 |
| 2015 | n_merge_3_mid | 8.0 | 45.0 | 0.0 |
| 2015 | n_merge_3_mid | 30.0 | 0.0 | 80.0 |
| 2015 | n_merge_3_mid | 31.0 | 30.0 | 0.0 |
| 2015 | n_merge_3_mid | 38.0 | 30.0 | 0.0 |
| 2015 | n_merge_3_mid | 50.0 | 0.0 | 80.0 |
| 2015 | ppo_original | 1.0 | 45.0 | 40.0 |
| 2015 | ppo_original | 8.0 | 45.0 | 40.0 |
| 2015 | ppo_original | 15.0 | 0.0 | 40.0 |
| 2015 | ppo_original | 22.0 | 0.0 | 40.0 |
| 2015 | ppo_original | 29.0 | 0.0 | 40.0 |
| 2015 | ppo_original | 31.0 | 30.0 | 0.0 |
| 2015 | ppo_original | 36.0 | 0.0 | 40.0 |
| 2015 | ppo_original | 38.0 | 30.0 | 0.0 |
| 2015 | ppo_static_original | 1.0 | 45.0 | 40.0 |
| 2015 | ppo_static_original | 1.0 | 45.0 | 40.0 |
| 2015 | ppo_static_original | 8.0 | 45.0 | 40.0 |
| 2015 | ppo_static_original | 15.0 | 0.0 | 40.0 |
| 2015 | ppo_static_original | 22.0 | 0.0 | 40.0 |
| 2015 | ppo_static_original | 29.0 | 0.0 | 40.0 |
| 2015 | ppo_static_original | 31.0 | 30.0 | 0.0 |
| 2015 | ppo_static_original | 36.0 | 0.0 | 40.0 |
| 2015 | ppo_static_original | 38.0 | 30.0 | 0.0 |
| 2016 | n_merge_2_early | 1.0 | 45.0 | 120.0 |
| 2016 | n_merge_2_early | 1.0 | 45.0 | 120.0 |
| 2016 | n_merge_2_early | 8.0 | 45.0 | 0.0 |
| 2016 | n_merge_2_early | 22.0 | 0.0 | 120.0 |
| 2016 | n_merge_2_early | 31.0 | 30.0 | 0.0 |
| 2016 | n_merge_2_early | 38.0 | 30.0 | 0.0 |
| 2016 | n_merge_3_early | 1.0 | 45.0 | 80.0 |
| 2016 | n_merge_3_early | 1.0 | 45.0 | 80.0 |
| 2016 | n_merge_3_early | 8.0 | 45.0 | 0.0 |
| 2016 | n_merge_3_early | 15.0 | 0.0 | 80.0 |
| 2016 | n_merge_3_early | 29.0 | 0.0 | 80.0 |
| 2016 | n_merge_3_early | 31.0 | 30.0 | 0.0 |
| 2016 | n_merge_3_early | 38.0 | 30.0 | 0.0 |
| 2016 | n_merge_3_mid | 1.0 | 45.0 | 80.0 |
| 2016 | n_merge_3_mid | 1.0 | 45.0 | 80.0 |
| 2016 | n_merge_3_mid | 8.0 | 45.0 | 0.0 |
| 2016 | n_merge_3_mid | 30.0 | 0.0 | 80.0 |
| 2016 | n_merge_3_mid | 31.0 | 30.0 | 0.0 |
| 2016 | n_merge_3_mid | 38.0 | 30.0 | 0.0 |
| 2016 | n_merge_3_mid | 50.0 | 0.0 | 80.0 |
| 2016 | ppo_original | 1.0 | 45.0 | 40.0 |
| 2016 | ppo_original | 8.0 | 45.0 | 40.0 |
| 2016 | ppo_original | 15.0 | 0.0 | 40.0 |
| 2016 | ppo_original | 22.0 | 0.0 | 40.0 |
| 2016 | ppo_original | 29.0 | 0.0 | 40.0 |
| 2016 | ppo_original | 31.0 | 30.0 | 0.0 |
| 2016 | ppo_original | 36.0 | 0.0 | 40.0 |
| 2016 | ppo_original | 38.0 | 30.0 | 0.0 |
| 2016 | ppo_static_original | 1.0 | 45.0 | 40.0 |
| 2016 | ppo_static_original | 1.0 | 45.0 | 40.0 |
| 2016 | ppo_static_original | 8.0 | 45.0 | 40.0 |
| 2016 | ppo_static_original | 15.0 | 0.0 | 40.0 |
| 2016 | ppo_static_original | 22.0 | 0.0 | 40.0 |
| 2016 | ppo_static_original | 29.0 | 0.0 | 40.0 |
| 2016 | ppo_static_original | 31.0 | 30.0 | 0.0 |
| 2016 | ppo_static_original | 36.0 | 0.0 | 40.0 |
| 2016 | ppo_static_original | 38.0 | 30.0 | 0.0 |
| 2017 | n_merge_2_early | 1.0 | 45.0 | 120.0 |
| 2017 | n_merge_2_early | 1.0 | 45.0 | 120.0 |
| 2017 | n_merge_2_early | 8.0 | 45.0 | 0.0 |
| 2017 | n_merge_2_early | 22.0 | 0.0 | 120.0 |
| 2017 | n_merge_2_early | 31.0 | 30.0 | 0.0 |
| 2017 | n_merge_2_early | 38.0 | 30.0 | 0.0 |
| 2017 | n_merge_3_early | 1.0 | 45.0 | 80.0 |
| 2017 | n_merge_3_early | 1.0 | 45.0 | 80.0 |
| 2017 | n_merge_3_early | 8.0 | 45.0 | 0.0 |
| 2017 | n_merge_3_early | 15.0 | 0.0 | 80.0 |
| 2017 | n_merge_3_early | 29.0 | 0.0 | 80.0 |
| 2017 | n_merge_3_early | 31.0 | 30.0 | 0.0 |
| 2017 | n_merge_3_early | 38.0 | 30.0 | 0.0 |
| 2017 | n_merge_3_mid | 1.0 | 45.0 | 80.0 |
| 2017 | n_merge_3_mid | 1.0 | 45.0 | 80.0 |
| 2017 | n_merge_3_mid | 8.0 | 45.0 | 0.0 |
| 2017 | n_merge_3_mid | 30.0 | 0.0 | 80.0 |
| 2017 | n_merge_3_mid | 31.0 | 30.0 | 0.0 |
| 2017 | n_merge_3_mid | 38.0 | 30.0 | 0.0 |
| 2017 | n_merge_3_mid | 50.0 | 0.0 | 80.0 |
| 2017 | ppo_original | 1.0 | 45.0 | 40.0 |
| 2017 | ppo_original | 8.0 | 45.0 | 40.0 |
| 2017 | ppo_original | 15.0 | 0.0 | 40.0 |
| 2017 | ppo_original | 22.0 | 0.0 | 40.0 |
| 2017 | ppo_original | 29.0 | 0.0 | 40.0 |
| 2017 | ppo_original | 31.0 | 30.0 | 0.0 |
| 2017 | ppo_original | 36.0 | 0.0 | 40.0 |
| 2017 | ppo_original | 38.0 | 30.0 | 0.0 |
| 2017 | ppo_static_original | 1.0 | 45.0 | 40.0 |
| 2017 | ppo_static_original | 1.0 | 45.0 | 40.0 |
| 2017 | ppo_static_original | 8.0 | 45.0 | 40.0 |
| 2017 | ppo_static_original | 15.0 | 0.0 | 40.0 |
| 2017 | ppo_static_original | 22.0 | 0.0 | 40.0 |
| 2017 | ppo_static_original | 29.0 | 0.0 | 40.0 |
| 2017 | ppo_static_original | 31.0 | 30.0 | 0.0 |
| 2017 | ppo_static_original | 36.0 | 0.0 | 40.0 |
| 2017 | ppo_static_original | 38.0 | 30.0 | 0.0 |
| 2018 | n_merge_2_early | 1.0 | 45.0 | 120.0 |
| 2018 | n_merge_2_early | 1.0 | 45.0 | 120.0 |
| 2018 | n_merge_2_early | 8.0 | 45.0 | 0.0 |
| 2018 | n_merge_2_early | 22.0 | 0.0 | 120.0 |
| 2018 | n_merge_2_early | 31.0 | 30.0 | 0.0 |
| 2018 | n_merge_2_early | 38.0 | 30.0 | 0.0 |
| 2018 | n_merge_3_early | 1.0 | 45.0 | 80.0 |
| 2018 | n_merge_3_early | 1.0 | 45.0 | 80.0 |
| 2018 | n_merge_3_early | 8.0 | 45.0 | 0.0 |
| 2018 | n_merge_3_early | 15.0 | 0.0 | 80.0 |
| 2018 | n_merge_3_early | 29.0 | 0.0 | 80.0 |
| 2018 | n_merge_3_early | 31.0 | 30.0 | 0.0 |

## 失败记录

无记录。

## 图件

- `benchmark_results/040_15_sya_lowIC_ppo_nitrogen_merge_counterfactual/figures/040_15_sy2014_ppo_nitrogen_merge_counterfactual.png`
- `benchmark_results/040_15_sya_lowIC_ppo_nitrogen_merge_counterfactual/figures/040_15_sy2015_ppo_nitrogen_merge_counterfactual.png`
- `benchmark_results/040_15_sya_lowIC_ppo_nitrogen_merge_counterfactual/figures/040_15_sy2016_ppo_nitrogen_merge_counterfactual.png`
- `benchmark_results/040_15_sya_lowIC_ppo_nitrogen_merge_counterfactual/figures/040_15_sy2017_ppo_nitrogen_merge_counterfactual.png`
- `benchmark_results/040_15_sya_lowIC_ppo_nitrogen_merge_counterfactual/figures/040_15_sy2018_ppo_nitrogen_merge_counterfactual.png`
- `benchmark_results/040_15_sya_lowIC_ppo_nitrogen_merge_counterfactual/figures/040_15_sy2019_ppo_nitrogen_merge_counterfactual.png`
- `benchmark_results/040_15_sya_lowIC_ppo_nitrogen_merge_counterfactual/figures/040_15_sy2020_ppo_nitrogen_merge_counterfactual.png`
- `benchmark_results/040_15_sya_lowIC_ppo_nitrogen_merge_counterfactual/figures/040_15_sy2021_ppo_nitrogen_merge_counterfactual.png`
- `benchmark_results/040_15_sya_lowIC_ppo_nitrogen_merge_counterfactual/figures/040_15_sy2022_ppo_nitrogen_merge_counterfactual.png`
- `benchmark_results/040_15_sya_lowIC_ppo_nitrogen_merge_counterfactual/figures/040_15_sy2023_ppo_nitrogen_merge_counterfactual.png`

## 输出表

- `benchmark_results/040_15_sya_lowIC_ppo_nitrogen_merge_counterfactual/tables/040_15_summary.csv`
- `benchmark_results/040_15_sya_lowIC_ppo_nitrogen_merge_counterfactual/tables/040_15_delta_vs_ppo_original.csv`
- `benchmark_results/040_15_sya_lowIC_ppo_nitrogen_merge_counterfactual/tables/040_15_daily.csv`
- `benchmark_results/040_15_sya_lowIC_ppo_nitrogen_merge_counterfactual/tables/040_15_management_events.csv`
- `benchmark_results/040_15_sya_lowIC_ppo_nitrogen_merge_counterfactual/tables/040_15_failures.csv`

耗时：142.8 秒。
