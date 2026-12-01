# Results 3.3图表记录

状态：FIGURES_READY_WITH_CAVEATS。
主比较：forecast minus historical。126及079已明确无增强+预报第四组；纠正此前把预报减增强称增量收益的建议。
数据检查：80个H/F策略均有完整十年；唯一键、策略均值与年度汇总逐项核对通过。
本轮以独立策略为抽样单位重新计算10000次percentile bootstrap，numpy随机种子20261101；不同于076的预报减增强比较，也不同于079的4000次随机流，区间轻微差异不代表旧结果错误。旧数据和统计文件保留。
PFP_N采用有效策略均值，有效数及未定义条目见表与CSV。
3.2风格：蓝色点线、零线、180mm宽、年度三上两下居中；主图热图RdBu_r零中心对称色标。
图表仅支持归档路线描述，合同可比性未全部闭合；不宣称预报因果效果、实务预报价值或不同预报质量效果。
未训练、未模拟、未新增天气数据或逐年显著性检验。

## 五站产量对比
- SY: F−H=-33.9 kg/ha；95% CI [-499.3, 442.1]。
- HL: F−H=-297.3 kg/ha；95% CI [-754.4, 122.6]。
- LC: F−H=-46.6 kg/ha；95% CI [-1142.2, 975.5]。
- YC: F−H=+127.4 kg/ha；95% CI [-1135.9, 1232.5]。
- FQ: F−H=+30.5 kg/ha；95% CI [-122.8, 202.7]。

## 图表的使用
正文使用figure_section33_main与完整汇总表；年度图作为补充，全部seed十年均值另存CSV便于核对。
尚不能写“新增预报在增强基础上的收益”。只有理想预报一路，不能构造预报质量梯度图。

# 3.3图名与图注

**Figure X. Differences in maize yield, irrigation, nitrogen application and resource productivity between perfect-weather-forecast and historical-weather PPO management across five Chinese agricultural sites, 2014–2023.** H denotes the historical-training route and F the archived perfect-weather-forecast route. All differences are F minus H. Panel A shows the difference in group-average ten-year mean grain yield; points are estimates and horizontal bars are exploratory 95% percentile bootstrap confidence intervals. Each policy is first averaged over the same ten evaluation years. Policies, rather than years, are independently resampled within each route (10,000 replicates, NumPy default_rng seed 20261101; linearly interpolated 2.5th and 97.5th percentiles). Same-numbered seeds are not assumed to be paired. Panel B shows 100×(F−H)/H calculated from route means for irrigation, nitrogen application, partial factor productivity of applied nitrogen (PFP_N) and evapotranspiration-based water productivity (WP_ET). The RdBu_r colour scale is centred on zero and symmetric: blue means negative, red positive and white near zero. Equal absolute changes have the same colour intensity. Colours encode numerical changes, not management benefit. PFP_N and WP_ET are means of annual policy-level ratios, rather than ratios of group means. Zero-N ratios remain undefined and are excluded; valid policy counts are reported in Table Sx. Other endpoints include eight policies per route. Intervals are unadjusted for multiple comparisons and conditional on the fixed years and archived weather schedules. Input-contract equivalence is not fully certified, so these are descriptive route contrasts rather than isolated causal forecast effects. There is no augmented-plus-forecast fourth group. Ideal information does not represent operational forecast accuracy.

**图X：五个中国农业站点2014—2023年理想天气预报与历史天气训练PPO策略的产量、水氮投入及资源生产率差异。** H为历史训练路线，F为归档的理想天气预报路线，差值均为F−H。A中点表示两组十年平均产量之差，横线为按训练策略独立重采样得到的探索性95%区间；零线左侧表示预报组产量较低，右侧表示较高。B为相对H组均值的百分比变化，蓝色表示减少、红色表示增加、白色表示接近零；颜色深浅仅反映变化幅度，不评价农业收益。PFP_N表示单位施氮量对应的籽粒产量，WP_ET表示单位蒸散耗水量对应的籽粒产量；两者保留年度比值先在策略内平均、再在组内平均的口径。零施氮时PFP_N未定义，不补零；详表列出有效策略数。每组共8个训练seed，评价期固定为2014—2023年，区间未作多重比较校正。由于运行合同尚未全部认证，结果是条件明确的路线比较，不能直接归因于预报信息本身。

**Figure Sx. Annual maize grain-yield differences between perfect-weather-forecast and historical-weather PPO management across SY, HL, LC, YC and FQ during 2014–2023.** Panels A–E correspond to the five sites in that order. Points show differences between annual group means of eight policies per route (F−H). Lines connect observations without smoothing. All panels have identical dimensions and the same vertical scale; dotted lines indicate zero. The bottom two panels are centred. Years are repeated evaluations of policies, not independent training replicates. No annual significance tests or significance symbols are used. Positive values mean higher yield in F and negative values lower yield. The input-contract and perfect-forecast limitations in Figure X also apply.

**图Sx：SY、HL、LC、YC和FQ五站点2014—2023年理想预报与历史训练PPO策略的逐年籽粒产量差异。** A—E依次对应上述五站。每个点为对应年份F组8个策略平均产量减H组8个策略平均产量；正值为F组较高，负值为较低。连线连接年度差值，未作平滑。五图大小和纵轴范围完全相同，水平虚线表示零差异，下排两图整体居中。年份属于同一组策略的重复评价，不视作独立训练重复，不进行逐年显著性检验。

**Table Sx. Site-specific management outcomes for historical and perfect-weather-forecast PPO routes.** H and F report means of policy-level ten-year averages; differences and percentages use F−H and 100×(F−H)/H. Bootstrap intervals concern absolute differences. Units and valid policy counts are supplied for every endpoint. Undefined PFP_N values are excluded rather than replaced with zero. WP_ET uses grain yield/(10×ETCP) in kg m−3. The exploratory intervals reflect training-seed variability under fixed evaluation conditions.
