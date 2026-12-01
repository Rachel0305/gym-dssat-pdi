import fs from 'node:fs/promises';
import path from 'node:path';
import {Presentation,PresentationFile} from 'file:///C:/Users/DELL/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const root=process.cwd(),out=path.join(root,'results/multisite_ppo_positioning_139_20261101'),render=path.join(out,'slide_previews');
await fs.mkdir(render,{recursive:true});
const p=Presentation.create({slideSize:{width:1280,height:720}});
function text(s,v,x,y,w,h,size=30,bold=false,color='#21394F'){const sh=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});sh.text=v;sh.text.style={typeface:'Microsoft YaHei',fontSize:size,bold,color};return sh;}
function slide(title,note){const s=p.slides.add();s.background.fill='#FFFFFF';text(s,title,60,32,1160,85,38,true);text(s,`研究定位审查  2026-11-01   ${p.slides.items.length}/12`,60,680,1150,24,16,false,'#657687');s.speakerNotes.text=note||'';return s;}
function body(s,lines){lines.forEach((v,i)=>text(s,v,75,150+i*95,1130,85,28));}
let s=slide('五站点PPO研究：我们完成了什么？','完整证据与限定见docs/2026-11-01_multisite_ppo_framework_positioning_review.md。');
text(s,'共享核心训练设置下的多站点经验评价',70,175,1130,95,42,true,'#246B8E');
body(s,['','各站分别训练策略，评价管理权衡及训练重复性。','推荐定位：经验评价与条件性局限。','当前证据不支持五站普适最优或减少调参成本。']);
s=slide('核心超参数共同，但完整训练配置不相同','80个历史/增强checkpoint元数据审计；checkpoint_metadata_audit.csv。');
body(s,['MaskablePPO模块；SB3 2.8.0；隐藏网络 [64,64]。','学习率0.0003；gamma=1；GAE lambda=1；clip=0.2。','entropy=0.01；rollout=batch=144；更新5轮。','100K报告checkpoint；每站每路线8个seed。','判定B：共同核心算法设置，站点化环境与观测。']);
s=slide('站点差异需要写进Methods','四站配置及YC training_config；site_environment_sources.csv。');
body(s,['历史组观测维数：SY25、HL24、LC26、YC22、FQ23。','SY/FQ originIC；HL/LC lowIC；YC沿用既有低IC链。','土壤、品种、物候和播种日期依站点设置。','H训练年份：SY/LC/FQ 2005–2013，HL/YC 2004–2013。','reward继承有记录；全运行合同与约束执行并未全部认证。']);
s=slide('基础管理表现：产量与投入共同评价','historical_baseline_evidence_5.csv；主参照四站expert，LC为farmer。数值为PPO减主参照。');
text(s,'站点        Δ产量 kg/ha       Δ灌溉 mm       Δ施氮 kg/ha',80,150,1120,50,27,true);
['SY               −275                  −93                   −93','HL               −165                  −82                   −94','LC               +117                  +48                   −85','YC              −1625                −111                 −135','FQ               −195                 −106                 −108'].forEach((v,i)=>text(s,v,80,220+i*65,1120,50,27));
text(s,'节资候选与增产候选各有代价；YC典型策略表现不足。',80,575,1120,60,27,true,'#246B8E');
s=slide('八个seed揭示最好策略之外的结果','075冻结诊断与本轮历史组汇总。N1/N3均为事后探索性规则。');
text(s,'站点       seed产量SD kg/ha      95%产量线未过      N3候选',80,155,1120,45,25,true);
['SY                    548                         2/8                     4/8','HL                    315                         2/8                     3/8','LC                    976                         1/8                     0/8','YC                    832                         7/8                     0/8','FQ                    222                         1/8                     4/8'].forEach((v,i)=>text(s,v,80,220+i*58,1120,45,26));
text(s,'这些计数不构成事先部署验收；固定日程不自动判失败。',80,565,1120,70,26,false,'#9D572A');
s=slide('天气增强：未观察到五站一致收益','冻结3.2：均产差SY−482、HL−324、LC−329、YC−247、FQ+61 kg/ha，区间均跨零；HL年际SD区间对方法敏感。');
s.images.add({blob:new Uint8Array(await fs.readFile(path.join(root,'results/section32_figures_20261031_attempt03/figure_section32_main.png'))),contentType:'image/png',alt:'Frozen weather augmentation contrasts',fit:'contain',position:{left:170,top:120,width:940,height:535}});
s=slide('理想预报：路线收益仍有站点差异','冻结3.3：F−H均产差−33.9、−297.3、−46.6、+127.4、+30.5；均产及年际SD区间均跨零。无增强+预报第四组。');
s.images.add({blob:new Uint8Array(await fs.readFile(path.join(root,'results/section33_three_panel_20261101/figure_section33_main.png'))),contentType:'image/png',alt:'Perfect forecast route contrasts',fit:'contain',position:{left:170,top:120,width:940,height:535}});
s=slide('已有研究限制了“首次”和“更全面”的主张','核对全文：Gautron arXiv2207.03270；Wu arXiv2204.10394；Kallenberg DOI10.1017/eds.2023.28；Saikai DOI10.1371/journal.pwat.0000169。');
body(s,['Wu等：已有两个地点的DSSAT与DRL实验。','CropGym：三地点天气训练、法国气候测试、PPO 15 runs。','Saikai等：1981–2010训练、2011–2020评价；30次为测试重复。','已有理想预报与预算节奏研究；本次其全文访问受限。','本研究应论证具体五站联合水氮评价的组合增量。']);
s=slide('哪些贡献可以写，哪些证据还不足','完整证据等级及推荐措辞见报告第6节。');
body(s,['A 多站共同框架评价：Moderate，限定为共享核心设置。','B 减少逐站调参成本：Unsupported，没有成本对照。','C 全seed与跨年证据：覆盖事实Strong，文献领先未证实。','D 天气扩展无一致收益：Moderate，仅限当前实验。','E 普适适用边界：Weak，可描述所测条件下的局限。']);
s=slide('四个Results小节形成评价逻辑','3.2/3.3为路线条件性比较；3.4聚焦训练seed分布，不重复年际SD。');
body(s,['3.1 基线竞争力：产量—水氮投入的候选权衡。','3.2 训练天气扩展：平均表现和年际波动。','3.3 理想未来信息：路线收益及资源代价。','3.4 训练重复性：最好、典型、最差和低表现表型。','全篇主线：共同设置能得到什么，以及结果有多可靠。']);
s=slide('推荐定位与三项内容贡献','推荐版本2；应用评价研究，不承诺新算法或部署有效性。');
body(s,['共享核心MaskablePPO设置下的多站点玉米水氮管理评价。','提供五个农业环境中独立策略的可追溯比较。','报告全部seed、多年产量、资源投入和下行表现。','量化两条天气扩展路线的站点差异及不确定性。','与已有研究比较具体证据，不靠站点和seed数量定义创新。']);
s=slide('向导师说明的结论与局限','报告第9节逐条回答七项导师质疑。');
body(s,['能运行、存在竞争性候选、可部署，是不同证据层次。','SY/HL专家投入高于PPO上限，节资部分受可行域限制。','YC历史组7/8低于95%产量线，不能只展示最好seed。','固定年份、小样本、事后规则和合同限制随文保留。','可进入论文整合；当前贡献更适合经验评价定位。']);
for(let i=0;i<p.slides.items.length;i++){const png=await p.export({slide:p.slides.items[i],format:'png',scale:1});await fs.writeFile(path.join(render,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));}
await(await PresentationFile.exportPptx(p)).save(path.join(root,'docs/2026-11-01_multisite_ppo_framework_positioning_review.pptx'));
console.log('exported 12 slides and previews');
